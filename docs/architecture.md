# WAVE//LAB System Architecture

**Status:** Phase 1 Complete — Milestone 1.2B Implemented (`grid.py`, `stability.py`, `fdtd.py`, `sources.py`, `analytical.py`, `media.py`, `boundaries.py`, `sensors.py`, `frequency.py`, `visualization.py`). Phase 2–3 modules will be added incrementally during their respective milestones.

---

## 1. Architectural Principles

1. **Physics-First Modularity:** Each layer (physical media, numerical discretisation, measurement acquisition, inverse optimisation, uncertainty quantification, and experimental design) has clean, single-purpose modules with explicit interfaces.
2. **Engine–Interface Independence:** `src/wave_lab/` must never import UI frameworks, plotting-app state, or notebook utilities. Interactive dashboards (`interface/`) or notebooks (`notebooks/`) are strictly consumers of the scientific engine.
3. **No Premature Abstractions:** Do not create complex class hierarchies, factory patterns, or plugin systems until concrete Phase 1/2/3 needs justify them. Prefer transparent NumPy/SciPy array functions and small immutable configuration dataclasses.
4. **Reproducibility by Design:** Every forward run, inversion, and experimental-design trial accepts explicit configuration objects and RNG seeds that can be serialized to `experiments/configurations/`.
5. **Non-Inverse-Crime Separation:** Data generation (`SyntheticTruthGenerator` / reference fine-grid or analytical runner) is decoupled from the inversion forward operator `F(m)` so inverse solvers never silently reuse exact ground-truth discretisations.

---

## 2. Repository Layout & Purpose of Each Major File

### Root & Configuration

| Path | Purpose | Status |
|---|---|---|
| `README.md` | Public project overview, milestone status, equations, setup, and references | Implemented |
| `pyproject.toml` | Package definition (`src/` layout), Python `>=3.11`, core/dev dependencies, `pytest` config | Implemented |
| `LICENSE` | Open-source MIT license (code) | Implemented |
| `CITATION.cff` | Standard citation metadata | Implemented |
| `.gitignore` | Excludes `.venv/`, caches, OS clutter, and heavy binary experiment outputs | Implemented |

### Documentation (`docs/`)

| Path | Purpose | Status |
|---|---|---|
| `docs/installation.md` | Host environment audit and Python 3.11+ virtual environment setup | Implemented |
| `docs/architecture.md` | This architectural specification and module boundary contract | Implemented |
| `docs/scientific-model.md` | Governing equations, units, discretisation choices, sign conventions, and open ambiguities | Implemented |
| `docs/mathematical-foundations.md` | Undergraduate-friendly derivations from multivariable calculus & linear algebra to PDEs & Bayes | Implemented |
| `docs/inverse-problem-formulation.md` | Squared-slowness contrast, complex phasor data model, objectives, and non-inverse-crime protocol | Implemented |

### Research Paper (`paper/`)

| Path | Purpose | Status |
|---|---|---|
| `paper/README.md` | Planned manuscript structure (`manuscript.tex`, `references.bib`, `figures/`, `manuscript.pdf`) | Planned (no manuscript yet) |

---

## 3. Target Scientific Engine (`src/wave_lab/`) — Planned Modular Design

All subpackage directories exist inside `WAVE-LAB/src/wave_lab/`; Milestone 1.1–1.2A modules are implemented and marked below while future modules await their milestones:

```text
src/wave_lab/
├── __init__.py                    # Public API exports (Implemented Phase 1)
├── visualization.py               # Decoupled Matplotlib snapshots, seismograms & spectral plots (Implemented M1.2B)
├── physics/                       # Phase 1: Physical models & domain definitions
│   ├── media.py                   # Constant-density heterogeneous media builders (Implemented M1.2A)
│   ├── sources.py                 # Wavelets & grid-normalized point injection (Implemented M1.1)
│   ├── boundaries.py              # Polynomial sponge absorbing layers & reflection metrics (Implemented M1.2A)
│   └── analytical.py              # 1D d'Alembert, standing modes, 1D/2D Green's functions (Implemented M1.1)
├── numerical/                     # Phase 1: Discretisation & explicit time stepping
│   ├── grid.py                    # Uniform 1D/2D Cartesian grid & interpolation weights (Implemented M1.1)
│   ├── stability.py               # CFL time-step validator & PPW dispersion checks (Implemented M1.1)
│   ├── fdtd.py                    # 1D/2D 2nd-order scalar FDTD solver + sponge support (Implemented M1.1–1.2A)
│   └── helmholtz.py               # Phase 2: 2D frequency-domain Helmholtz solver (Planned)
├── measurements/                  # Phase 1–2: Virtual acquisition & noise
│   ├── sensors.py                 # Point, linear, ring & grid arrays with sponge guards (Implemented M1.2B)
│   ├── frequency.py               # e^{-i*omega*t} phasor & FFT extraction (Implemented M1.2B)
│   └── acquisition.py             # Multi-shot phasor acquisition, INV-001 & truth isolation (Implemented P2.1)
├── reconstruction/                # Phase 2: Inverse problem & optimisation
│   ├── parameterization.py        # Squared-slowness contrast m=(c0/c)^2-1 & ROI packing (Implemented P2.1)
│   ├── problem.py                 # AcquisitionGeometry & InverseProblemSpec data-vector packing (Implemented P2.1)
│   ├── objectives.py              # Complex residuals, LS/weighted/Gaussian-NLL & diagnostics (Implemented P2.2A)
│   ├── forward_operator.py        # Clean forward/adjoint operator interface F(m) and J^T r (Planned P2.2–2.3)
│   ├── regularization.py          # Tikhonov (L2, gradient, Laplacian) and smooth Total Variation (Planned P2.2)
│   └── optimization.py            # Gradient descent / L-BFGS-B / Gauss-Newton wrappers + grad checks (Planned P2.2–2.3)
├── uncertainty/                   # Phase 2–3: Noise, mismatch, and Bayesian UQ
│   ├── noise.py                   # Circular complex Gaussian noise injection & global SNR (Implemented P2.1)
│   ├── mismatch.py                # Controlled model-error wrappers (c0 bias, sensor jitter, etc.) (Planned P3)
│   └── posterior.py               # Laplace / Gauss-Newton covariance & uncertainty maps (Planned P2.4+)
└── experiment_design/             # Phase 3: Adaptive acquisition (RQ1 & RQ2)
    ├── sensor_selection.py        # Uniform, random, and uncertainty/info-gain placement baselines
    ├── frequency_selection.py     # Single, uniform, random, and adaptive frequency strategies
    └── joint_design.py            # Joint sensor-frequency acquisition loop
```

### Data Flow Between Layers (Planned)

```text
  [Medium + Grid + Source + Boundary]
                  │
                  ▼
     [Stability & Dispersion Guard] ──(raises ValueError if CFL violated)
                  │
                  ▼
       [FDTD / Helmholtz Solver] ──► full field snapshots p(x, y, t)
                  │
                  ▼
       [Virtual Sensor Operator] ──► traces y(t) or phasors P(omega)
                  │
        (Independent Truth Path adds noise / model mismatch without sharing grid)
                  │
                  ▼
     [Inverse & Uncertainty Engine] ──► m_hat(x, y) + posterior sigma(x, y)
                  │
                  ▼
     [Experimental Design Policy] ──► next sensor x_s* and/or frequency f*
```

---

## 4. Planned Test, Notebook, Experiment, and UI Boundaries

- **`tests/` (`Planned`):** Automated `pytest` verification organized into `physics/`, `numerical/`, `reconstruction/`, and `validation/`. Every public solver function requires unit and convergence tests.
- **`notebooks/` (`Planned`):** Educational and exploratory walkthroughs organized into `foundations/`, `simulations/`, `reconstruction/`, and `research/`. Reusable logic lives in `src/wave_lab/`, never duplicated inside notebooks.
- **`experiments/` (`Planned`):** Declarative configs (`configurations/`), reproducible benchmark runners (`benchmarks/`), and output summaries (`results/`).
- **`interface/` (`Planned`):** Deferred until Phase 2 validation completes; any future React app will communicate with `wave_lab` through a thin local API layer without altering the mathematical core.
