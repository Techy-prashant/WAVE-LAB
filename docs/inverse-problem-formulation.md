# Inverse Problem Formulation & Synthetic Data Protocol (Phase 2.1–2.2A)

**Status:** Phase 2.2A Active (`Formulation, INV-001 benchmark, complex residuals, and data-misfit objectives implemented; regularisation, adjoints, and optimisers not yet implemented`).

---

## 1. Forward Problem

Under **Model B** (constant-density linear acoustics with spatially uniform equilibrium density $\rho_0$ and spatially varying sound speed $c(\mathbf{x})$):

$$\frac{1}{c(\mathbf{x})^2}\frac{\partial^2 p}{\partial t^2} - \nabla^2 p = s_p(\mathbf{x}, t)$$

or in the time-harmonic frequency domain under $p(\mathbf{x}, t) = \operatorname{Re}[P(\mathbf{x})e^{-i\omega t}]$:

$$\nabla^2 P(\mathbf{x}, \omega) + \frac{\omega^2}{c(\mathbf{x})^2} P(\mathbf{x}, \omega) = -S_p(\mathbf{x}, \omega)$$

The forward operator $F$ maps an unknown medium parameter vector $m$ to predicted complex pressure measurements $F(m) \in \mathbb{C}^M$ at known sensor coordinates and frequencies.

---

## 2. Unknown Parameter & Parameterisation Choice

We compare two candidate parameterisations:

| Criterion | Direct Sound Speed $c(\mathbf{x})$ | Dimensionless Squared-Slowness Contrast $m(\mathbf{x}) = (c_0/c(\mathbf{x}))^2 - 1$ |
|---|---|---|
| Numerical scale | $\sim 1500\text{ m/s}$ | $O(1)$ (e.g., $[-0.1736, 0.0]$ for a $+10\%$ inclusion in $1500\text{ m/s}$ water) |
| Homogeneous background | $c \equiv c_0$ | $m \equiv 0$ |
| PDE / Born linearity | Nonlinear ($1/c^2$) | Affine-linear in Helmholtz operator $\frac{\omega^2}{c_0^2}(1 + m)P$ |
| Physical bounds | $c_{\min} \le c \le c_{\max}$ | $m_{\min} = (c_0/c_{\max})^2 - 1 \le m \le (c_0/c_{\min})^2 - 1$ |

**Selected Parameterisation (Design Decision):** `SquaredSlownessParameterization` (`reconstruction/parameterization.py`) estimates dimensionless contrast $m(\mathbf{x}) = (c_0/c(\mathbf{x}))^2 - 1$ inside a bounded Region of Interest ($\Omega_{\text{ROI}}$), with $m = 0$ ($c = c_0$) fixed in the known outer buffer/sponge region. Sound speed is recovered via $c(\mathbf{x}) = c_0 / \sqrt{1 + m(\mathbf{x})}$.

---

## 3. Measurement Operator & Representation

We compare three candidate data representations:
1. **Time-domain traces $p(\mathbf{x}_r, t_n)$:** High dimensionality ($N_s N_r N_t$), strong cycle skipping, and large adjoint memory footprint.
2. **Frequency-domain amplitude only $|P(\mathbf{x}_r, \omega)|$:** Insensitive to phase wrapping but discards phase-delay/travel-time information, worsening non-uniqueness.
3. **Complex frequency-domain pressure phasors $P(\mathbf{x}_r, \omega_k) \in \mathbb{C}$ (Recommended):** Compact ($N_s \times N_r \times N_f$), retains both amplitude and phase under the $e^{-i\omega t}$ convention, and directly supports Phase 2/3 multifrequency continuation and RQ2.

Stacked complex vector $y \in \mathbb{C}^M$ ($M = N_{\text{src}} N_{\text{sens}} N_{\text{freq}}$) maps isometrically to real vector $[\operatorname{Re}(y), \operatorname{Im}(y)] \in \mathbb{R}^{2M}$ (`InverseProblemSpec.complex_to_real_vector`) so real and complex $L_2$ norms are never silently mixed.

---

## 4. Objective Functions & Complex Residuals (`Implemented P2.2A`)

Implemented in `reconstruction/objectives.py`:

1. **Complex Data Residual (`complex_residual`):**
   $$r(m) = F(m) - y \in \mathbb{C}^{N_{\text{src}} \times N_{\text{sens}} \times N_f}$$
   Preserves source, sensor, and frequency ordering, and packs isometrically to $\mathbb{R}^{2M}$ via $[\operatorname{Re}(r), \operatorname{Im}(r)]$.

2. **Ordinary Complex Least-Squares (`least_squares_objective`):**
   $$J_{\text{LS}}(m) = \frac{1}{2} \| r(m) \|_2^2 = \frac{1}{2} \sum_{j=1}^M \left( (\operatorname{Re} r_j)^2 + (\operatorname{Im} r_j)^2 \right) = \frac{1}{2} \sum_{j=1}^M \overline{r_j}\, r_j$$
   Always uses complex conjugation (never unconjugated $r^T r$).

3. **Weighted Least-Squares (`weighted_least_squares_objective`):**
   $$J_W(m) = \frac{1}{2} \| W r(m) \|_2^2 = \frac{1}{2} \sum_{j=1}^M w_j^2 |r_j|^2$$
   Weights $w_j \ge 0$ are real, non-negative **amplitude weights** (e.g., inverse standard deviation $w_j = 1/\sigma_j$), so squaring them produces inverse-variance weighting $1/\sigma_j^2$.

4. **Circular Complex Gaussian Negative Log-Likelihood (`gaussian_nll_objective`):**
   Under $\varepsilon_{\text{Re}}, \varepsilon_{\text{Im}} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{comp}}^2)$ ($\mathbb{E}[|\varepsilon|^2] = 2\sigma_{\text{comp}}^2$):
   $$J_{\text{NLL}}(m) = \sum_{j=1}^M \left(\frac{(\operatorname{Re} r_j)^2}{2\sigma_{\text{comp}}^2} + \frac{(\operatorname{Im} r_j)^2}{2\sigma_{\text{comp}}^2}\right) = \frac{\|r(m)\|_2^2}{2\sigma_{\text{comp}}^2} = J_W(m)\big|_{w = 1/\sigma_{\text{comp}}}$$
   *(Normalization note: if one instead whitens by total complex noise standard deviation $\sqrt{2}\,\sigma_{\text{comp}}$, one obtains $\frac{1}{2}\|r\|_2^2/(2\sigma_{\text{comp}}^2) = \|r\|_2^2 / (4\sigma_{\text{comp}}^2)$, differing by a constant factor of $0.5$ that rescales $\lambda$ when combined with regularisation $\lambda R(m)$.)*

5. **Diagnostic Metrics (`residual_metrics`, `objective_breakdown`):**
   Reports absolute residual norm $\|r\|_2$, relative residual $\|r\|_2 / \|y\|_2$ (safely returning `None` when $\|y\|_2 = 0$), and per-source, per-sensor, and per-frequency norms and objective contributions.

Regularised inversion in Phase 2.2B+ will add $\lambda R(m)$ to form $J(m) = J_{\text{data}}(m) + \lambda R(m)$.

---

## 5. Noise Model & SNR Definition

Synthetic measurements follow $y_{\text{noisy}} = y_{\text{clean}} + \varepsilon$ (`uncertainty/noise.py`) with circularly symmetric i.i.d. complex Gaussian noise $\varepsilon_{\text{Re}}, \varepsilon_{\text{Im}} \sim \mathcal{N}(0, \sigma_{\text{comp}}^2)$.

**Global Complex-Energy SNR Definition:**

$$\text{SNR}_{\text{dB}} = 10 \log_{10} \frac{\|y_{\text{clean}}\|_2^2}{\mathbb{E}[\|\varepsilon\|_2^2]} = 10 \log_{10} \frac{\frac{1}{M}\sum_{j=1}^M |y_{\text{clean},j}|^2}{2\sigma_{\text{comp}}^2}$$

Chosen over sensor-wise SNR because weak-signal shadow sensors would otherwise receive artificially vanishing noise. Both `target_snr_db` and the finite-sample `realized_snr_db` are stored; clean observations `y_clean` are never overwritten.

---

## 6. Regularisation Candidates (To Be Evaluated in Phase 2.2)

- **Zero-order Tikhonov ($L_2$ deviation from background):** $R(m) = \frac{1}{2}\|m\|_2^2$ — penalises large contrast amplitudes toward water background $m=0$.
- **Smoothness Tikhonov ($H^1$ gradient):** $R(m) = \frac{1}{2}\|\nabla_h m\|_2^2$ — suppresses pixel-scale oscillations but blurs sharp inclusion boundaries.
- **Smooth Total Variation (TV):** $R(m) = \sum \sqrt{|\nabla_h m|^2 + \beta^2}$ — preserves sharp circular boundaries better than $L_2$ smoothing, at the cost of nonlinearity and staircasing risk.

Regularisation weights $\lambda$ will be selected experimentally only in Phase 2.2+.

---

## 7. Parameter Bounds

Physical sound-speed bounds $[c_{\min}, c_{\max}] = [1000, 2500]\text{ m/s}$ guarantee $1 + m(\mathbf{x}) > 0$ ($m \in [-0.64, +1.25]$ for $c_0 = 1500\text{ m/s}$), preventing unphysical imaginary sound speeds or solver blow-up during optimisation.

---

## 8. Identifiability Limitations

- **Limited-angle / sparse aperture:** With $N_s = 8$ sources and $N_r = 16$ sensors at a single frequency ($100\text{ kHz}$, $\lambda_0 = 15\text{ mm}$), high-wavenumber modes beyond the diffraction limit ($\sim \lambda_0 / 2 \approx 7.5\text{ mm}$) lie in the numerical null-space.
- **Nonlinearity & cycle skipping:** When an unknown inclusion induces a travel-time phase shift exceeding $\pi$ radians at $100\text{ kHz}$, single-frequency local gradient descent from $m=0$ may experience phase-wrapping / cycle-skipping challenges (to be tested in future reconstruction milestones).
- **Constant-density Model B:** Does not account for real density variations $\rho(\mathbf{x})$.

---

## 9. Inverse Crime Prevention

Synthetic data in `INV-001` is generated independently from the planned reconstruction solver:
- **Forward data-generation grid:** $\Delta x_{\text{fwd}} = 0.5\text{ mm}$ ($401\times 401$ interior, $491\times 491$ with $45$-cell sponge, $30\text{ PPW}$ at $100\text{ kHz}$, CFL safety $0.75$).
- **Planned reconstruction grid:** $\Delta x_{\text{rec}} = 2.0\text{ mm}$ ($101\times 101$ interior, $65\times 65 = 4225$ ROI parameters — $4\times$ coarser grid spacing than forward truth, plus additive complex Gaussian noise).
- **Strict data isolation:** `load_reconstruction_dataset()` reads only `reconstruction_data.npz` and `config.json`; the true medium field and inclusion geometry are withheld in the private research workspace.

---

## 10. Benchmark Design (`INV-001` — Blind Public Dataset)

- **Domain:** $0.20\text{ m} \times 0.20\text{ m}$ water ($c_0 = 1500\text{ m/s}$, $\rho_0 = 1000\text{ kg/m}^3$).
- **Hidden target:** A localized heterogeneous inclusion inside the ROI (true sound speed and geometry intentionally withheld).
- **Acquisition:** $8$ sources and $16$ sensors on concentric ring $r = 0.08\text{ m}$ centered at $(0.10, 0.10)\text{ m}$; Ricker excitation $f_0 = 100\text{ kHz}$; $T = 0.20\text{ ms}$; target $\text{SNR} = 25\text{ dB}$ (`seed = 42`).

---

## 11. Lower-Frequency Companion Benchmark Design (`Proposed` — Cycle-Skipping Study)

`INV-001` (`100 kHz`) remains the primary blind reference benchmark. For future multifrequency continuation experiments to mitigate cycle skipping on moderate-contrast targets, we propose evaluating lower frequencies alongside `100 kHz`:

| Candidate Frequency $f$ | $\lambda_0 = c_0 / f$ | $\text{PPW}$ ($\Delta x_{\text{rec}}=2\text{ mm}$) | Sponge $22.5\text{ mm}$ in $\lambda_0$ |
|---|---|---|---|
| $25\text{ kHz}$ | $60.0\text{ mm}$ | $30.0$ | $0.38\,\lambda_0$ *(thin)* |
| $40\text{ kHz}$ | $37.5\text{ mm}$ | $18.75$ | $0.60\,\lambda_0$ |
| $60\text{ kHz}$ | $25.0\text{ mm}$ | $12.50$ | $0.90\,\lambda_0$ |
| $80\text{ kHz}$ | $18.75\text{ mm}$ | $9.38$ | $1.20\,\lambda_0$ |
| $100\text{ kHz}$ (`INV-001`) | $15.0\text{ mm}$ | $7.50$ | $1.50\,\lambda_0$ |

- **Proposed Frequency-Continuation Sequence (Hypothesis):** `[40 kHz, 60 kHz, 100 kHz]`. Starting at $40\text{ kHz}$ widens the basin of attraction while keeping domain width at $5.3\lambda_0$ and sponge thickness at $0.60\lambda_0$ (extendable with wider sponge / longer $T > 0.25\text{ ms}$ if needed); $60\text{ kHz}$ refines intermediate structure; $100\text{ kHz}$ sharpens boundaries.
- **Limitations:** Lower frequencies have weaker Born scattering ($\propto \omega^2$) and require wider sponge layers or longer acquisition windows to prevent low-frequency boundary reflections and transient overlap.
