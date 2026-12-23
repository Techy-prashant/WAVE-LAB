<div align="center">

# WAVE-LAB
### The Mathematics of Seeing the Invisible

**Computational acoustics. Inverse scattering. Scientific exploration.**

[![Phase 1](https://img.shields.io/badge/Phase_1-Forward_FDTD_Validated-2ea44f)](#5-current-capabilities)
[![Phase 2.2A](https://img.shields.io/badge/Phase_2.2A-Objectives_Implemented-0969da)](#5-current-capabilities)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab)](#8-installation-and-quick-start)
[![Code License](https://img.shields.io/badge/Code_License-MIT-black)](LICENSE)
[![Data License](https://img.shields.io/badge/Dataset_%26_Figures-CC_BY_4.0-lightgrey)](#13-contributing-licensing-and-contact)

<br>

![WAVE-LAB 2D Acoustic Wave Propagation and Scattering](docs/figures/hero_wave_propagation.png)

*Three-stage 2D scalar FDTD simulation (`dx = 1 mm`, `60 kHz` Ricker source, polynomial sponge ABC) showing wavefront propagation and scattering across an illustrative heterogeneous inclusion.*

</div>

---

## 1. Project Overview

**WAVE-LAB** is an open computational research laboratory investigating how hidden material properties can be inferred from acoustic wave measurements. Rather than building a black-box simulator, every module is developed to test mathematical and physical hypotheses under controlled numerical conditions—separating forward wave physics, virtual measurement acquisition, and inverse-problem formulation.

| **The Research Question** | **What Currently Works** | **What's Next** |
|---|---|---|
| Can we reconstruct hidden material properties by observing how acoustic waves propagate through and scatter from an unknown medium—even with sparse, noisy sensors and imperfect physical models? | • 1D & 2D scalar FDTD solvers<br>• Heterogeneous constant-density media<br>• Polynomial sponge absorbing boundaries<br>• Virtual sensor arrays (point, linear, ring, grid)<br>• $e^{-i\omega t}$ phasor & FFT extraction<br>• Planar interface reflection validation<br>• Squared-slowness parameterisation & complex objectives | • Regularisation ($L_2$, Tikhonov, TV)<br>• Adjoint-state gradients & Taylor checks<br>• First baseline inverse reconstructions on blind benchmark `INV-001`<br>• Adaptive sensor & frequency selection (RQ1–RQ3) |

---

## 2. Research Question and Motivation

> *How can we obtain the most useful information about an unknown physical environment using a limited number of acoustic measurements, when observations contain noise and our forward physical model is imperfect?*

In medical ultrasound tomography, non-destructive material testing, and geophysical imaging, the interior of an object cannot be observed directly. Instead, waves are emitted from boundary sources, scattered by internal heterogeneities, and recorded by a finite number of sensors. Recovering the interior medium $m(\mathbf{x})$ from boundary data $y = F(m) + \varepsilon$ is **ill-posed**: sparse apertures create non-uniqueness, noise destabilises inversion, and multiple scattering makes $F(m)$ nonlinear.

*Scope note:* All current WAVE-LAB experiments are **synthetic numerical studies** under linear constant-density acoustics. Clinical or physical hardware imaging capability is not claimed.

---

## 3. Visual Results and Experiments

All visuals below are generated directly from the `wave_lab` solver and measurement pipeline (using an illustrative toy scatterer; `INV-001`'s true target remains withheld).

### Wave Propagation & Wavefield Scattering

Isolating the scattered field $p_{\text{scat}} = p_{\text{total}} - p_{\text{incident}}$ reveals how an unknown inclusion perturbs an incoming acoustic wave:

![Wavefield Separation: Incident, Total, and Scattered Fields](docs/figures/scattering_interface.png)

### Virtual Sensor Measurements & Frequency Analysis

Virtual sensor arrays record time-domain pressure traces at sub-cell interpolated coordinates (`SensorArray2D`), which are transformed into complex $e^{-i\omega t}$ pressure phasors (`extract_phasors`) and broadband spectra (`extract_fft_spectrum`):

| Virtual Sensor Array & Scattered Seismograms | Spectral Content & Complex Phasor Response |
|---|---|
| ![Virtual Sensor Array and Scattered Seismograms](docs/figures/sensor_measurements.png) | ![Frequency Analysis and Complex Phasors](docs/figures/frequency_analysis.png) |

---

## 4. Scientific and Mathematical Foundations

Detailed derivations, units, and sign conventions are maintained in [docs/scientific-model.md](docs/scientific-model.md), [docs/mathematical-foundations.md](docs/mathematical-foundations.md), and [docs/inverse-problem-formulation.md](docs/inverse-problem-formulation.md).

- **Acoustic Wave Equation (Model B — Constant-Density Heterogeneous Medium):**
  $$\frac{1}{c(\mathbf{x})^2}\frac{\partial^2 p}{\partial t^2} - \nabla^2 p = s_p(\mathbf{x}, t)$$
- **Explicit 2D FDTD & CFL Stability:** Central second-order finite differences enforce:
  $$c_{\max}\Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \leq 1$$
- **Time-Harmonic Helmholtz & Squared-Slowness Parameterisation:** Under $p(\mathbf{x}, t) = \mathrm{Re}\left[P(\mathbf{x})e^{-i\omega t}\right]$, the unknown medium is parameterised as dimensionless squared-slowness contrast $m(\mathbf{x}) = \left(\frac{c_0}{c(\mathbf{x})}\right)^2 - 1$.
- **Inverse Problem & Regularised Objective:** Synthetic measurements follow:
  $$y = F(m) + \epsilon$$
  where $\epsilon$ is circular complex Gaussian noise. Regularised inversion targets:
  $$m^* = \arg\min_m \left[ \frac{1}{2}\|F(m) - y\|_2^2 + \lambda\|Lm\|_2^2 \right]$$
  *Current status:* Forward simulation, parameterisation, complex data-misfit objectives, and noise calibration are implemented; regularisation $\lambda\|Lm\|_2^2$, adjoint gradients, and optimisation solvers are **not yet completed**.

---

## 5. Current Capabilities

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

## 6. Validation and Test Results

Every implemented module is verified against analytical solutions, convergence benchmarks, and unit tests (`57 passed` in clean-environment `pytest` with one documented coarse-grid PPW warning in a fast synthetic unit test):

- **1D & 2D Analytical & Convergence Benchmarks:** Second-order $O(\Delta x^2, \Delta t^2)$ convergence verified against 1D d'Alembert, 1D/2D standing modes, and 1D/2D free-space Green's convolutions.
- **Smooth Heterogeneous Self-Convergence:** Measured Cauchy convergence rate of `~2.0006` across refined 2D grids.
- **Sponge Boundary Reflection Benchmark:** Maximum relative boundary reflection of `~0.0044` (`-47.13 dB`) in 2D (`45`-cell polynomial sponge) against an oversized reflection-free reference domain.
- **Normal-Incidence Interface Validation:** Separated incident, reflected, and transmitted phasors match equal-density normal-incidence predictions $R = (c_2 - c_1)/(c_2 + c_1)$ and $T = 2c_2/(c_1 + c_2)$ within `0.3%–2.0%` DFT error in 1D and 2D.

| 1D FDTD Spatial Grid Convergence | `INV-001` Blind Acquisition Geometry & ROI |
|---|---|
| ![1D FDTD Spatial Convergence](docs/figures/numerical_validation_convergence.png) | ![INV-001 Blind Acquisition Geometry](docs/figures/virtual_sensor_ring.png) |

---

## 7. Architecture and Repository Structure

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
├── tests/                  # physics/, numerical/, measurements/, reconstruction/
├── notebooks/              # simulations/ & reconstruction/ educational notebooks
├── experiments/inverse/INV-001/  # Blind dataset (reconstruction_data.npz, config.json)
├── docs/                   # Scientific model, math foundations, inverse formulation & figures
└── paper/                  # Planned research manuscript directory
```

See [docs/architecture.md](docs/architecture.md) for module boundaries and [docs/math-rendering-test.md](docs/math-rendering-test.md) for equation rendering checks.

---

## 8. Installation and Quick Start

```bash
git clone https://github.com/Techy-prashant/WAVE-LAB.git
cd WAVE-LAB

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

pytest -v
```

See [docs/installation.md](docs/installation.md) for `uv` setup instructions.

---

## 9. Reproducing Experiments

- **Run the full verification suite:** `pytest -v`
- **Explore interactive simulations & blind dataset loading:**
  - [notebooks/simulations/01_sensors_frequency_and_interface.ipynb](notebooks/simulations/01_sensors_frequency_and_interface.ipynb)
  - [notebooks/reconstruction/02_inverse_problem_and_synthetic_data.ipynb](notebooks/reconstruction/02_inverse_problem_and_synthetic_data.ipynb)
- **Blind benchmark (`INV-001`):** See [experiments/inverse/INV-001/README.md](experiments/inverse/INV-001/README.md). To avoid the inverse crime, forward measurements (`dx = 0.5 mm`) and intended reconstruction grids (`dx = 2.0 mm`) are decoupled, and the true inclusion field is withheld.

---

## 10. Current Limitations

- **Constant-density scalar acoustics (Model B):** Varies $c(\mathbf{x})$ at uniform $\rho_0$, omitting variable density $\rho(\mathbf{x})$, attenuation, elastic shear waves, and nonlinearity.
- **Approximate sponge boundaries:** Polynomial scalar sponges are frequency-dependent and require $2\text{–}4\lambda_0$ padding; CPML is deferred to future staggered-grid solvers.
- **Numerical dispersion:** Second-order FDTD requires $\ge 10\text{–}15$ points per minimum wavelength ($\text{PPW}$).
- **Synthetic data only:** No physical laboratory measurements are included yet.
- **Reconstruction not yet completed:** Regularisation, adjoint-state gradients, and optimisation solvers are still under development.

---

## 11. Research Roadmap

WAVE-LAB is structured around three interconnected research questions (ongoing investigations, not yet claimed results):

1. **RQ1 — Adaptive Sensor Placement:** Selecting informative sensor locations using posterior uncertainty.
2. **RQ2 — Adaptive Frequency Selection:** Balancing low-frequency basin widening against high-frequency resolution under cost and noise budgets.
3. **RQ3 — Robustness to Model Mismatch:** Quantifying and mitigating errors from wrong background sound speed, sensor jitter, and unmodelled physics.

Future publications and LaTeX source will live in [paper/README.md](paper/README.md) (`manuscript.tex`, `references.bib`, `figures/`, `manuscript.pdf`).

---

## 12. References and Citations

- D. Colton and R. Kress, *Inverse Acoustic and Electromagnetic Scattering Theory*, 4th ed., Springer, 2019 (`DOI: 10.1007/978-3-030-30351-8`).
- G. Bao, *"Mathematical analysis and numerical methods for inverse scattering problems,"* *Proc. ICM 2022*, Vol. 7, EMS Press, pp. 5034–5055 (`DOI: 10.4171/ICM2022/5`).
- C. Borges and L. Greengard, *"High-order accurate inverse scattering for two-dimensional acoustic media,"* *Inverse Problems* (multifrequency inverse scattering reference).
- A. Javaherian and B. T. Cox, *"Ray-based inversion accounting for scattering for biomedical ultrasound tomography,"* *Inverse Problems* 37(11), 115003 (2021), `DOI: 10.1088/1361-6420/ac28ed`.
- B. E. Treeby and B. T. Cox, *"k-Wave: MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields,"* *J. Biomed. Opt.* 15(2), 021314 (2010), `DOI: 10.1117/1.3360308`.

For citation metadata, see [CITATION.cff](CITATION.cff).

---

## 13. Contributing, Licensing, and Contact

- **Code License:** [MIT License](LICENSE)
- **Synthetic Dataset (`experiments/inverse/INV-001/`) & Figures (`docs/figures/`):** **CC BY 4.0**
- **Future Research Paper (`paper/`):** **CC BY 4.0** (subject to eventual publication venue requirements)
- **Contributing & Security:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)
