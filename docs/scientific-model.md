# Scientific Specification

**Status:** Phase 1 Complete — Milestone 1.2B Implemented & Validated (2nd-order scalar heterogeneous FDTD, grids, CFL checks, point sources, polynomial sponge boundaries, virtual sensor arrays, $e^{-i\omega t}$ phasor extraction, and normal-incidence interface validation). Model C variable-density acoustics remains **Planned** (not yet implemented).  
**Purpose:** Define the exact physical models, governing equations, coordinate systems, unit conventions, interface limitations, boundary behaviour, and discretisation contracts.

---

## 1. Physical Regime & Coordinate Conventions

- **Spatial Domain (2D):** $\Omega = [0, L_x] \times [0, L_y] \subset \mathbb{R}^2$, with coordinates $\mathbf{x} = (x, y)$ in metres ($\text{m}$).
- **Physical Interpretation of 2D Acoustics:** A 2D model assumes physical properties and wavefields are invariant along the third coordinate $z$. Consequently, a point source in $(x, y)$ physically corresponds to an **infinite line source** perpendicular to the 2D plane, exhibiting cylindrical spreading ($\sim 1/\sqrt{r}$) and a trailing wake in the time domain (because Huygens' sharp-pulse principle holds in odd spatial dimensions such as 3D and 1D, but not in 2D).
- **Time Domain:** $t \in [0, T]$ in seconds ($\text{s}$).
- **SI Units:**
  - Length: $\text{m}$
  - Time: $\text{s}$
  - Acoustic pressure perturbation: $p$ in $\text{Pa}$ ($\text{kg}\cdot\text{m}^{-1}\cdot\text{s}^{-2}$)
  - Particle velocity: $\mathbf{v} = (v_x, v_y)$ in $\text{m/s}$
  - Equilibrium density: $\rho(\mathbf{x})$ in $\text{kg/m}^3$
  - Bulk modulus: $K(\mathbf{x})$ in $\text{Pa}$
  - Sound speed: $c(\mathbf{x}) = \sqrt{K(\mathbf{x}) / \rho(\mathbf{x})}$ in $\text{m/s}$
  - Frequency: $f$ in $\text{Hz}$, angular frequency $\omega = 2\pi f$ in $\text{rad/s}$

---

## 2. Governing Physical Models (Strictly Separated)

Per project rules, different acoustic models must **never** be mixed without explicitly tracking their assumptions.

### Model A: Homogeneous Linear Acoustic Wave Equation (Phase 1 Baseline)

Assumes constant background density $\rho_0$ and constant bulk modulus $K_0$, small acoustic perturbations ($|p| \ll K_0$, $|\mathbf{v}| \ll c_0$), zero ambient flow, and zero viscosity/attenuation:

$$\rho_0 \frac{\partial \mathbf{v}}{\partial t} = -\nabla p, \qquad \frac{\partial p}{\partial t} = -K_0 \nabla \cdot \mathbf{v} + q(\mathbf{x}, t)$$

Eliminating $\mathbf{v}$ gives the second-order scalar wave equation with $c_0 = \sqrt{K_0 / \rho_0}$:

$$\frac{\partial^2 p}{\partial t^2} = c_0^2 \left( \frac{\partial^2 p}{\partial x^2} + \frac{\partial^2 p}{\partial y^2} \right) + f_p(\mathbf{x}, t)$$

where $f_p(\mathbf{x}, t) = \partial_t q(\mathbf{x}, t)$ is the pressure-rate source term (exact units and sign documented in Section 4 below).

### Model B: Heterogeneous Constant-Density Acoustic Model (Current Milestone 1.1 Target)

Assumes **spatially uniform equilibrium density** $\rho(\mathbf{x}) = \rho_0$ and spatially varying bulk modulus $K(\mathbf{x})$, yielding spatially varying sound speed $c(\mathbf{x}) = \sqrt{K(\mathbf{x}) / \rho_0}$:

$$\frac{1}{c(\mathbf{x})^2} \frac{\partial^2 p}{\partial t^2} - \nabla^2 p = s_p(\mathbf{x}, t) \qquad \Longleftrightarrow \qquad \frac{\partial^2 p}{\partial t^2} = c(\mathbf{x})^2 \nabla^2 p + c(\mathbf{x})^2 s_p(\mathbf{x}, t)$$

Because $\rho_0$ is constant, $\nabla \cdot (\frac{1}{\rho_0}\nabla p) = \frac{1}{\rho_0}\nabla^2 p$, so **no gradient $\nabla c$ or $\nabla \rho$ term appears** in the PDE. In terms of volumetric mass injection rate $\dot{m}_{\text{vol}}$ ($\text{kg}\cdot\text{m}^{-3}\cdot\text{s}^{-1}$) or pressure-rate injection $q = c^2 \dot{m}_{\text{vol}}$, the source density is $s_p = \partial_t \dot{m}_{\text{vol}}$ with SI units $\text{Pa}/\text{m}^2$.

> **Material-Interface Assumptions & Limitations of Model B:**
> 1. **Missing Density Contrast:** Physically, normal-incidence reflection at a planar interface between $(c_1, \rho_1)$ and $(c_2, \rho_2)$ depends on acoustic impedance $Z = \rho c$:
>    $$R_{\text{physical}} = \frac{Z_2 - Z_1}{Z_2 + Z_1} = \frac{\rho_2 c_2 - \rho_1 c_1}{\rho_2 c_2 + \rho_1 c_1}$$
>    Under constant density ($\rho_1 = \rho_2 = \rho_0$), Model B forces continuous $\partial_n p$ across interfaces and reduces reflection to $R_{\text{Model B}} = \frac{c_2 - c_1}{c_2 + c_1}$. Consequently:
>    - Two media with equal sound speed ($c_1 = c_2$) and different densities ($\rho_1 \ne \rho_2$) produce **zero reflection** in Model B.
>    - Two media with matched impedance ($\rho_1 c_1 = \rho_2 c_2$) produce **spurious reflections** in Model B whenever $c_1 \ne c_2$.
>    - Oblique-incidence (Fresnel) reflection angles and amplitudes deviate whenever density contrasts are significant.
> 2. **Sharp Discontinuity Discretisation Error:** On a collocated Cartesian grid without sub-cell effective-medium averaging, step jumps in $c(\mathbf{x})$ introduce staircasing on curved boundaries and degrade spatial convergence from $O(\Delta x^2)$ to $O(\Delta x)$ across the interface.

### Model C: General Variable-Density Pressure Model (**Future Model — Not Yet Implemented**)

When both density $\rho(\mathbf{x})$ and bulk modulus $K(\mathbf{x}) = \rho(\mathbf{x}) c(\mathbf{x})^2$ vary spatially, momentum conservation requires dividing $\nabla p$ by $\rho(\mathbf{x})$ before taking divergence:

$$\rho(\mathbf{x}) \frac{\partial \mathbf{v}}{\partial t} = -\nabla p, \qquad \frac{\partial p}{\partial t} = -K(\mathbf{x}) \nabla \cdot \mathbf{v} + q(\mathbf{x}, t)$$

Eliminating $\mathbf{v}$ gives the **general variable-density scalar pressure equation**:

$$\frac{1}{K(\mathbf{x})} \frac{\partial^2 p}{\partial t^2} - \nabla \cdot \left( \frac{1}{\rho(\mathbf{x})} \nabla p \right) = \tilde{s}(\mathbf{x}, t) \qquad \text{with } K(\mathbf{x}) = \rho(\mathbf{x}) c(\mathbf{x})^2$$

Notice that expanding $\nabla \cdot (\rho^{-1}\nabla p) = \rho^{-1}\nabla^2 p + \nabla(\rho^{-1})\cdot\nabla p$ captures physical impedance continuity ($p$ and $\frac{1}{\rho}\partial_n p$ continuous at interfaces). Model C is **explicitly not implemented in Milestone 1.1** and is planned for a staggered-grid $(\mathbf{v}, p)$ solver in later phases (including RQ3 density-mismatch investigations).

### Model D: Frequency-Domain Helmholtz Equations (Phase 2/3 Multifrequency & RQ2)

Under the explicit time-harmonic convention $p(\mathbf{x}, t) = \operatorname{Re}\!\left[P(\mathbf{x})\, e^{-i\omega t}\right]$ (so $\partial_t \leftrightarrow -i\omega$ and $\partial_t^2 \leftrightarrow -\omega^2$):

- **Homogeneous Helmholtz:**
  $$\nabla^2 P(\mathbf{x}) + k_0^2 P(\mathbf{x}) = -S(\mathbf{x}, \omega), \qquad k_0 = \frac{\omega}{c_0}$$
- **Heterogeneous Constant-Density Helmholtz:**
  $$\nabla^2 P(\mathbf{x}) + \frac{\omega^2}{c(\mathbf{x})^2} P(\mathbf{x}) = -S(\mathbf{x}, \omega)$$
- **Heterogeneous Variable-Density Helmholtz:**
  $$\nabla \cdot \left( \frac{1}{\rho(\mathbf{x})} \nabla P(\mathbf{x}) \right) + \frac{\omega^2}{K(\mathbf{x})} P(\mathbf{x}) = -S(\mathbf{x}, \omega)$$

With the $e^{-i\omega t}$ convention, outgoing radiating waves behave asymptotically in 2D as $H_0^{(1)}(k_0 r) \sim \sqrt{\frac{2}{\pi k_0 r}}\, e^{i(k_0 r - \pi/4)}$ (Hankel function of the **first** kind), and the Sommerfeld radiation condition is $\lim_{r \to \infty} \sqrt{r} \left(\frac{\partial P}{\partial r} - i k_0 P\right) = 0$.

---

## 3. Initial Numerical Discretisation (Phase 1 Target)

- **Spatial Grid:** Uniform Cartesian mesh with $N_x \times N_y$ grid points, spacings $\Delta x, \Delta y > 0$.
- **Second-Order Central Spatial Differences:**
  $$\frac{\partial^2 p}{\partial x^2}\bigg|_{i,j}^n \approx \frac{p_{i+1,j}^n - 2p_{i,j}^n + p_{i-1,j}^n}{\Delta x^2}, \qquad \frac{\partial^2 p}{\partial y^2}\bigg|_{i,j}^n \approx \frac{p_{i,j+1}^n - 2p_{i,j}^n + p_{i,j-1}^n}{\Delta y^2}$$
- **Second-Order Central Time Stepping (Leapfrog):**
  $$p_{i,j}^{n+1} = 2p_{i,j}^n - p_{i,j}^{n-1} + \Delta t^2 c_{i,j}^2 \left( \nabla_h^2 p_{i,j}^n + s_{i,j}^n \right)$$
  (or the staggered-grid velocity-pressure equivalent if Model C / PML is selected — see Ambiguity #1 below).
- **Mandatory CFL Stability Constraint:**
  $$C = c_{\max} \Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \le 1$$
  In code, enforce a safety factor $\alpha_{\text{CFL}} \in (0, 1)$, e.g. $C \le \alpha_{\text{CFL}} = 0.9$, to account for boundary terms and floating-point roundoff.
- **Accuracy Requirement (Points Per Wavelength — PPW):**
  To keep second-order FDTD numerical dispersion acceptable, enforce/warn on:
  $$\text{PPW} = \frac{\lambda_{\min}}{\max(\Delta x, \Delta y)} = \frac{c_{\min}}{f_{\max} \max(\Delta x, \Delta y)} \ge 10\text{–}15$$

---

## 4. Source, Startup, Boundary & Sensor Contracts (Milestone 1.1 Audited)

- **Point-Source Dimensional & Discrete Delta Scaling:**
  - In **2D**, $s_p(\mathbf{x}, t) = w(t)\,\delta(x - x_s)\delta(y - y_s)$ has units $\text{Pa}/\text{m}^2$, $\delta(\mathbf{x}-\mathbf{x}_s)$ has units $\text{m}^{-2}$, and $w(t)$ has units $\text{Pa}$. `build_spatial_weights_2d` distributes bilinear weights divided by $\Delta x \Delta y$ so $\sum_{i,j} w_{i,j}\Delta x \Delta y = 1$.
  - In **1D**, $s_p(x, t) = w(t)\,\delta(x - x_s)$ has units $\text{Pa}/\text{m}^2$, $\delta(x-x_s)$ has units $\text{m}^{-1}$, and $w(t)$ has units $\text{Pa}/\text{m}$. `build_spatial_weights_1d` normalizes linear weights by $\Delta x$ so $\sum_i w_i \Delta x = 1$.
  - **Matching 2D Analytical Green's Function:** For causal point excitation starting from rest at $t=0$:
    $$G_{2\text{D}}(r, t) = \frac{H(t - r/c_0)}{2\pi \sqrt{t^2 - (r/c_0)^2}} \quad [\text{s}^{-1}], \qquad p(\mathbf{x}, t) = \int_0^t w(\tau)\, G_{2\text{D}}(r, t - \tau)\, d\tau \quad [\text{Pa}]$$
    (and $G_{1\text{D}}(x, t) = \frac{c_0}{2} H(t - |x|/c_0)$ in $\text{m/s}$). Both `fdtd.py` and `analytical.py` treat sources as causal ($s_p = 0$ for $t < 0$).
- **Taylor Startup & Discrete Source Quadrature Equivalence:**
  Step $0 \to 1$ uses $p^1 = p^0 + \Delta t v_0 + \frac{\Delta t^2}{2} c^2 (\nabla_h^2 p^0 + s^0)$. For a causal source starting from rest, the factor $\frac{1}{2}$ on $s^0$ corresponds exactly to trapezoidal quadrature from $\tau = 0$, matching analytical convolutions without a $\Delta t / 2$ phase lag.
- **Soft Additive Source Injection & Artefacts:**
  Sources add to the PDE RHS so scattered waves traverse the source unobstructed. Near-field accuracy within 1–2 cells of the source differs from the continuous $r \to 0$ logarithmic singularity due to 4-node bilinear smearing, and 2nd-order stencils introduce grid-axis vs. diagonal anisotropy unless $\text{PPW} \ge 10\text{–}15$.
- **Outer Boundaries (Milestone 1.2A Audited & Implemented):**
  - `dirichlet` ($p = 0$): enforces hard sign-inverting reflections ($R = -1$); boundary nodes are clamped to zero, discarding source weight placed on boundary nodes.
  - `neumann` ($\partial_n p = 0$): implemented via 2nd-order centered ghost reflection ($p_{-1} = p_1$), producing $R = +1$ reflections. The resulting operator is self-adjoint in the **trapezoidal quadrature inner product** (boundary edge weight $\frac{1}{2}$, corner weight $\frac{1}{4}$). Consequently, interior-to-interior reciprocity holds to machine precision even across Neumann wall bounces, whereas placing a point source directly on a Neumann wall with uniform $1/(\Delta x\Delta y)$ normalization scales its amplitude by $0.5$ (edge) or $0.25$ (corner) relative to interior-to-wall reciprocity.
  - `sponge` (`SpongeConfig`, **Implemented M1.2A**): solves $\frac{1}{c(\mathbf{x})^2}(\partial_{tt}p + \sigma(\mathbf{x})\partial_t p) = \nabla^2 p + s_p$ in outer padding strips using centered time damping $\gamma = \frac{1}{2}\sigma\Delta t$ ($p^{n+1} = [2p^n - (1-\gamma)p^{n-1} + \Delta t^2 c^2(\nabla_h^2 p^n + s^n)]/(1+\gamma)$), preserving the exact $C \le 1$ CFL stability bound for all $\gamma \ge 0$. Uses polynomial taper $\sigma(u) = \sigma_{\max} u^p$ with WKB scaling $\sigma_{\max} = (p+1)\alpha c_{\text{ref}} / L_s$ and additive corner damping $\sigma_x + \sigma_y$. When padding heterogeneous layered media, `AcousticMedium.padded()` extends boundary sound speeds via `mode="edge"` to prevent artificial jumps at the sponge entrance.
- **Virtual Sensors (`sensors.py`, Implemented M1.2B):**
  `SensorArray1D` and `SensorArray2D` support point, linear, circular/ring ($\theta$ counter-clockwise from $+x$ in radians), and rectangular grid arrays in SI metres, reusing `Grid1D/2D.interpolation_weights`. When a `SpongeConfig` is supplied, sensors are validated to lie strictly inside the undamped physical interior unless `allow_in_sponge=True`.
- **Frequency-Domain Extraction (`frequency.py`, Implemented M1.2B):**
  Under $p(\mathbf{x}, t) = \operatorname{Re}[P(\mathbf{x})e^{-i\omega t}]$, complex phasors are extracted via positive-exponential projection $\frac{2}{\sum w_k}\sum_k w_k p(\mathbf{x}, t_k)e^{+i\omega t_k}$ (and conjugated `rfft` spectra). Requires uniform time sampling, $f < f_{\text{Nyquist}} = 1/(2\Delta t)$, explicit transient exclusion via `t_start` (warns if omitted), and optional `trim_to_cycles=True` to suppress off-bin spectral leakage for single-tone steady-state signals. Frequency resolution is $\Delta f = 1 / T_w$.
- **Normal-Incidence Planar Interface Validation (`test_interface_validation.py`, Implemented M1.2B):**
  Incident, reflected, and transmitted waves are separated by subtracting a homogeneous control simulation ($c \equiv c_1$) from the layered simulation ($p_{\text{refl}} = p_{\text{total}} - p_{\text{inc}}$). Measured amplitudes are compared against $R = (c_2 - c_1)/(c_2 + c_1)$ and $T = 2c_2/(c_1 + c_2)$, which hold **strictly under normal incidence, equal density ($\rho_1 = \rho_2$), and scalar pressure continuity**—never for oblique incidence or variable-density media.

---

## 5. Inverse Problem & Uncertainty Specification (Phase 2.1 Defined)

See [inverse-problem-formulation.md](inverse-problem-formulation.md) for the complete mathematical derivation and benchmark design.

- **Parameterisation (`Implemented P2.1`):** Dimensionless squared-slowness contrast $m(\mathbf{x}) = (c_0 / c(\mathbf{x}))^2 - 1$ (`SquaredSlownessParameterization`), bounded within $[m_{\min}, m_{\max}]$ derived from physical sound-speed limits $[c_{\min}, c_{\max}]$.
- **Observation Model (`Implemented P2.1`):**
  $$y = F(m) + \varepsilon, \qquad \varepsilon = \varepsilon_{\text{Re}} + i\,\varepsilon_{\text{Im}}, \quad \varepsilon_{\text{Re}}, \varepsilon_{\text{Im}} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2 I)$$
  where $y \in \mathbb{C}^{N_{\text{src}} \times N_{\text{rec}} \times N_f}$ stacks complex $e^{-i\omega t}$ pressure phasors and $\sigma$ is calibrated to a target global SNR ($\text{dB}$).
- **Regularised Objective (`Planned P2.2`):**
  $$J(m) = \frac{1}{2} \| W(F(m) - y) \|_2^2 + \lambda R(m)$$
- **Adjoint-State Gradient Validation (`Planned P2.3`):**
  Every analytical/adjoint gradient $\nabla_m J(m)$ must match finite-difference directional derivatives $\frac{J(m + h d) - J(m - h d)}{2h}$ across multiple random directions $d$ before optimisation results are trusted.
- **Non-Inverse-Crime Protocol (`Implemented P2.1`):**
  Synthetic benchmark `INV-001` generates observations on a $401\times 401$ interior grid ($\Delta x_{\text{fwd}} = 0.5\text{ mm}$) with $45$-cell sponge padding, whereas the intended Phase 2.2 reconstruction grid is $101\times 101$ ($\Delta x_{\text{rec}} = 2.0\text{ mm}$, $4\times$ coarser) with ground truth strictly isolated from reconstruction inputs.

---

## 6. Design Decisions Locked for Phase 1 & Remaining Open Questions

### Locked Phase 1 Choices (Confirmed 2026-12-22)

1. **PDE Formulation Path:** Start Milestone 1.1 with **2nd-order scalar pressure FDTD** ($\frac{1}{c^2}\partial_{tt}p = \nabla^2 p + s_p$) for mathematical clarity and direct verification against 1D/2D analytical benchmarks; later add **1st-order staggered-grid velocity-pressure $(\mathbf{v}, p)$ FDTD** for variable-density media $\rho(\mathbf{x})$ (RQ3) and CPML boundaries.
2. **Array Indexing & Source/Sign Convention:**
   - Grid arrays use `(nx, ny)` (`indexing="ij"`), so `p[i, j]` corresponds directly to $p(x_i, y_j)$.
   - Time-harmonic convention: $p(\mathbf{x}, t) = \operatorname{Re}[P(\mathbf{x})e^{-i\omega t}]$, with time-domain PDE $\frac{1}{c(\mathbf{x})^2}\partial_{tt} p - \nabla^2 p = s_p(\mathbf{x}, t)$ and matching Helmholtz RHS $\nabla^2 P + \frac{\omega^2}{c(\mathbf{x})^2}P = -S_p(\mathbf{x}, \omega)$.
   - Point sources are soft additive injections scaled by $1/\Delta x$ (1D) or $1/(\Delta x \Delta y)$ (2D) via linear/bilinear spatial weights.
3. **Default Physical Reference Scale:** Use **water/ultrasound SI defaults** ($c_0 = 1500\text{ m/s}$, $0.2\text{ m} \times 0.2\text{ m}$ domain, $f_0 \sim 50\text{–}150\text{ kHz}$) for physical benchmarks and notebooks, alongside clean **dimensionless** ($c_0 = 1.0$, $L = 1.0$) analytical and convergence tests. (The solver accepts arbitrary positive SI parameters.)
4. **Absorbing Boundary Strategy (Milestone 1.2):** Start with a **smooth sponge damping layer** on the 2nd-order scalar solver (transparent derivation and straightforward reflection testing), upgrading to **CPML** when introducing the 1st-order staggered-grid solver.

### Remaining Open Questions (For Phase 2 / Phase 3)

5. **Time-Domain vs. Frequency-Domain Coupling for Phase 2 / RQ2:** Choose whether Phase 2/3 inversion primarily solves sparse frequency-domain Helmholtz systems $A(\omega, m)P = -S$ (paired with FDTD synthetic truth to avoid inverse crime) or time-domain FWI.
6. **Scatterer Contrast & Aperture Geometry:** Select target contrast regimes ($\pm 5\%$ Born vs. $\pm 20\text{–}50\%$ multiple scattering) and limited-aperture geometries for Phase 2/3 benchmarks.
7. **Posterior Uncertainty Approximation in Phase 2/3:** Select tractable posterior approximations (e.g., Laplace / low-rank Gauss–Newton Hessian or smooth basis parameterisation) for Bayesian experimental design.
