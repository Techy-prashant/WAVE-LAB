# WAVE-LAB
### The Mathematics of Seeing the Invisible

WAVE-LAB is an open computational research project exploring acoustic wave propagation, inverse scattering, and the reconstruction of hidden material properties from limited and noisy measurements.

---

## 1. The Research Question

> *Can we infer the hidden properties of a material by sending acoustic waves through it, observing how they scatter, and analysing measurements collected by virtual sensors?*

WAVE-LAB separates computational imaging into two complementary problems:

- **The Forward Problem (Implemented & Validated):** Given a known acoustic medium $c(\mathbf{x})$, source waveform, and boundary conditions, solve the wave equation numerically to predict pressure fields $p(\mathbf{x}, t)$ and record virtual sensor signals $y = F(m)$.
- **The Inverse Problem (Formulation & Objectives Implemented; Reconstruction Not Yet Completed):** Given only noisy sensor measurements $y$ and known source/sensor geometry (with the true medium hidden), estimate the unknown medium parameters $m(\mathbf{x})$.

---

## 2. Why It Matters

Acoustic inverse scattering underpins a wide range of scientific and engineering imaging modalities:

- **Medical ultrasound tomography** (imaging soft-tissue sound-speed variations).
- **Non-destructive testing** (detecting internal voids or inclusions in engineered materials).
- **Material characterisation & geophysical imaging** (inferring subsurface or internal structure from boundary recordings).
- **Scientific computing & experimental design** (studying how sensor placement and frequency selection affect ill-posed inverse problems).

*Scope note:* All current WAVE-LAB results are **synthetic numerical experiments** under linear constant-density acoustics; clinical or experimental field imaging capability is not claimed.

---

## 3. Scientific Foundations

Full derivations, variable definitions, and sign conventions are documented in [docs/scientific-model.md](docs/scientific-model.md), [docs/mathematical-foundations.md](docs/mathematical-foundations.md), and [docs/inverse-problem-formulation.md](docs/inverse-problem-formulation.md).

- **Acoustic Wave Equation (Model B — Constant-Density Heterogeneous Medium):**
  $$\frac{1}{c(\mathbf{x})^2}\frac{\partial^2 p}{\partial t^2} - \nabla^2 p = s_p(\mathbf{x}, t)$$
- **Finite-Difference Time-Domain (FDTD):** Explicit second-order central differences with exact CFL stability enforcement ($c_{\max}\Delta t \sqrt{1/\Delta x^2 + 1/\Delta y^2} \le 1$) and polynomial sponge absorbing boundaries.
- **Helmholtz Equation & Complex Measurements:** Under $p(\mathbf{x}, t) = \operatorname{Re}[P(\mathbf{x})e^{-i\omega t}]$, complex frequency-domain phasors satisfy $\nabla^2 P + (\omega/c(\mathbf{x}))^2 P = -S_p$, parameterised via dimensionless squared-slowness contrast $m(\mathbf{x}) = (c_0/c(\mathbf{x}))^2 - 1$.
- **Inverse Scattering & Ill-Posedness:** Synthetic observations follow:
  $$y = F(m) + \varepsilon$$
  where $F$ is the forward operator, $m$ is the unknown medium contrast, and $\varepsilon$ is additive circular complex Gaussian noise. Regularised inversion aims to solve:
  $$m^* = \arg\min_m \left[ \|F(m) - y\|_2^2 + \lambda \|Lm\|_2^2 \right]$$
  balancing data misfit against prior regularisation $\lambda\|Lm\|_2^2$ to tame ill-posedness and noise amplification. *At the current stage, the forward solver, inverse parameterisation, complex data-misfit objectives, and blind benchmark dataset are implemented; regularisation, adjoint gradients, and optimisation solvers are not yet completed.*

![2D Acoustic Wavefield Snapshot](docs/figures/wave_propagation_2d.png)

---

## 4. Current Progress

| Component | Status |
|---|---|
| 1D acoustic FDTD | Implemented and validated |
| 2D acoustic FDTD | Implemented and validated |
| Heterogeneous media (constant density) | Implemented |
| Sponge absorbing boundaries | Implemented and benchmarked |
| Virtual sensors (point, linear, ring, grid) | Implemented |
| Frequency-domain measurements ($e^{-i\omega t}$ phasors) | Implemented |
| Planar interface validation | Implemented |
| Inverse parameterisation ($m = (c_0/c)^2 - 1$) | Implemented |
| Complex measurement formulation & noise model | Implemented |
| `INV-001` blind synthetic benchmark | Generated (ground truth withheld) |
| Complex residuals & objective functions | Implemented and tested |
| Regularisation, adjoint gradients & optimisation | Not yet completed |
| Actual inverse reconstruction | Not yet completed |
| Adaptive sensor placement | Research direction |
| Adaptive frequency selection | Research direction |
| Model-mismatch robustness | Research direction |

---

## 5. Numerical Validation

All implemented forward and objective modules are verified via automated `pytest` suites:

- **1D & 2D FDTD Convergence:** Second-order $O(\Delta x^2, \Delta t^2)$ convergence verified against 1D d'Alembert, 1D/2D standing modes, and 1D/2D free-space Green's convolutions (including unequal-spacing 2D grids).
- **2D Smooth Heterogeneous Self-Convergence:** Measured Cauchy convergence rate of `~2.0006` across refined grids on a smooth Gaussian anomaly.
- **2D Sponge Reflection Benchmark:** Maximum relative boundary reflection of `~0.0044` (`-47.13 dB`) against an oversized reflection-free reference domain (`45`-cell polynomial sponge in homogeneous 2D medium).
- **Normal-Incidence Interface Validation:** Separated incident, reflected, and transmitted phasors match equal-density normal-incidence predictions $R = (c_2 - c_1)/(c_2 + c_1)$ and $T = 2c_2/(c_1 + c_2)$ within `0.3%–2.0%` DFT error in 1D and 2D.
- **Public Test Suite:** Verified with `pytest` covering physics, numerical FDTD/sponge/interface validation, virtual sensors/phasors, inverse parameterisation, complex residuals, and objective functions.

| Toy Heterogeneous Medium (Illustrative) | 1D FDTD Spatial Convergence |
|---|---|
| ![Toy Heterogeneous Medium](docs/figures/heterogeneous_toy_medium.png) | ![1D FDTD Spatial Convergence](docs/figures/numerical_validation_convergence.png) |

| `INV-001` Blind Acquisition Geometry | Extracted 60 kHz Phasor Amplitude & Phase |
|---|---|
| ![INV-001 Blind Acquisition Geometry](docs/figures/virtual_sensor_ring.png) | ![Frequency Amplitude and Phase](docs/figures/frequency_amplitude_phase.png) |

---

## 6. Architecture

```text
WAVE-LAB/
├── src/wave_lab/
│   ├── physics/            # analytical.py, boundaries.py, media.py, sources.py
│   ├── numerical/          # grid.py, stability.py, fdtd.py
│   ├── measurements/       # sensors.py, frequency.py, acquisition.py
│   ├── reconstruction/     # parameterization.py, problem.py, objectives.py
│   ├── uncertainty/        # noise.py
│   ├── experiment_design/  # Planned (Phase 3)
│   └── visualization.py    # Matplotlib wavefield, seismogram & spectral plots
├── tests/                  # Automated pytest verification suite
├── notebooks/              # Educational notebooks (simulations/ & reconstruction/)
├── experiments/inverse/INV-001/  # Blind synthetic dataset (reconstruction_data.npz, config.json)
├── docs/                   # Scientific model, math foundations, inverse formulation & figures
└── paper/                  # Planned research manuscript directory
```

See [docs/architecture.md](docs/architecture.md) for module boundaries and [experiments/inverse/INV-001/README.md](experiments/inverse/INV-001/README.md) for the blind dataset specification.

---

## 7. Research Questions (Ongoing)

WAVE-LAB is designed to investigate three connected research questions (not yet claimed as established contributions):

1. **Adaptive Sensor Placement:** Can we choose the next sensor position intelligently based on current reconstruction uncertainty?
2. **Adaptive Frequency Selection:** Can a small, selected set of frequencies achieve comparable or better reconstruction at lower cost than dense broadband sweeps?
3. **Robustness to Model Mismatch:** How severely does reconstruction degrade under imperfect physical assumptions (wrong background sound speed, sensor-position errors, unmodelled attenuation/density), and how can we mitigate it?

---

## 8. Installation and Reproducibility

```bash
git clone https://github.com/Techy-prashant/WAVE-LAB.git
cd WAVE-LAB

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

pytest -v
```

See [docs/installation.md](docs/installation.md) for details (including `uv` setup).

---

## 9. Research Literature

Key foundational references informing WAVE-LAB:

- D. Colton and R. Kress, *Inverse Acoustic and Electromagnetic Scattering Theory*, 4th ed., Springer, 2019 (`DOI: 10.1007/978-3-030-30351-8`).
- G. Bao, *"Mathematical analysis and numerical methods for inverse scattering problems,"* *Proc. ICM 2022*, Vol. 7, EMS Press, pp. 5034–5055 (`DOI: 10.4171/ICM2022/5`).
- C. Borges and L. Greengard, *"High-order accurate inverse scattering for two-dimensional acoustic media,"* *Inverse Problems* (multifrequency inverse scattering reference).
- A. Javaherian and B. T. Cox, *"Ray-based inversion accounting for scattering for biomedical ultrasound tomography,"* *Inverse Problems* 37(11), 115003 (2021), `DOI: 10.1088/1361-6420/ac28ed`.
- B. E. Treeby and B. T. Cox, *"k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields,"* *J. Biomed. Opt.* 15(2), 021314 (2010), `DOI: 10.1117/1.3360308`.

---

## 10. Limitations

- **Constant-density scalar acoustics (Model B):** Varies $c(\mathbf{x})$ at uniform density $\rho_0$, omitting variable density $\rho(\mathbf{x})$, elastic shear waves, attenuation, and nonlinear propagation.
- **Approximate sponge boundaries:** Polynomial scalar sponges are frequency-dependent and require $2\text{–}4\lambda_0$ padding; CPML is not yet implemented.
- **Numerical dispersion:** Second-order FDTD requires $\ge 10\text{–}15$ points per minimum wavelength ($\text{PPW}$) to control phase errors.
- **Synthetic data only:** All benchmarks use synthetic simulations; no physical hardware measurements are included.
- **Reconstruction not yet completed:** Regularisation, adjoint gradients, and optimisation solvers are still under development.

---

## 11. Research Paper

See [paper/README.md](paper/README.md) for the planned manuscript structure (`manuscript.tex`, `references.bib`, `figures/`, `manuscript.pdf`). No manuscript or PDF is published yet.

---

## 12. Citation, Licensing, and Contribution

- **Code License:** [MIT License](LICENSE)
- **Synthetic Dataset (`experiments/inverse/INV-001/`) & Figures (`docs/figures/`):** **CC BY 4.0**
- **Future Research Paper (`paper/`):** **CC BY 4.0** (subject to eventual publication venue requirements)
- **Citation:** See [CITATION.cff](CITATION.cff)
- **Contributing & Security:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)
