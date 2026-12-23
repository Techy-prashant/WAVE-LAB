# Mathematical Foundations of WAVE//LAB

**Audience:** Written for a motivated learner with a single-variable and multivariable calculus foundation who is progressively building fluency in linear algebra, differential equations, numerical analysis, and inverse problems.

**Status:** Phase 1 Complete — Milestone 1.2B Educational Reference (covers implemented 1D/2D forward constant-density heterogeneous FDTD, sponge layers, virtual sensors, $e^{-i\omega t}$ phasor extraction, and normal-incidence interface validation, plus planned Phase 2–3 inverse/Bayesian methods).

---

## 1. How Acoustic Waves Arise from Conservation Laws

Sound is a travelling disturbance of pressure and tiny back-and-forth fluid motion around an equilibrium state. Let:
- $p(\mathbf{x}, t)$ be the small **acoustic pressure** above/below ambient pressure ($\text{Pa}$),
- $\mathbf{v}(\mathbf{x}, t) = (v_x, v_y)$ be the **particle velocity** ($\text{m/s}$),
- $\rho_0$ be the resting **density** ($\text{kg/m}^3$),
- $K_0$ be the **bulk modulus** ($\text{Pa}$), measuring how strongly the fluid resists compression.

### Step 1: Newton's Second Law (Momentum Conservation)
If pressure is higher on the left than on the right, fluid accelerates toward lower pressure. In multivariable calculus terms, the gradient $\nabla p = (\partial_x p, \partial_y p)$ points toward *increasing* pressure, so acceleration points in $-\nabla p$:

$$\rho_0 \frac{\partial \mathbf{v}}{\partial t} = -\nabla p$$

### Step 2: Compression + Mass Conservation
If velocity points *inward* into a small region (negative divergence, $\nabla \cdot \mathbf{v} < 0$), fluid piles up, compresses, and pressure rises:

$$\frac{\partial p}{\partial t} = -K_0 \nabla \cdot \mathbf{v}$$

### Step 3: Combining into the Wave Equation
Take $\partial_t$ of the second equation and substitute $\partial_t \mathbf{v} = -\frac{1}{\rho_0} \nabla p$:

$$\frac{\partial^2 p}{\partial t^2} = -K_0 \nabla \cdot \left( \frac{\partial \mathbf{v}}{\partial t} \right) = \frac{K_0}{\rho_0} \nabla \cdot (\nabla p) = c_0^2 \nabla^2 p$$

where the **sound speed** is:

$$c_0 = \sqrt{\frac{K_0}{\rho_0}} \quad [\text{m/s}]$$

Stiffer fluids (larger $K_0$) push back faster, increasing $c_0$; denser fluids (larger $\rho_0$) have more inertia, reducing $c_0$. In 2D Cartesian coordinates, the Laplacian is $\nabla^2 p = \frac{\partial^2 p}{\partial x^2} + \frac{\partial^2 p}{\partial y^2}$.

---

## 2. Why 2D Waves Behave Differently from 1D and 3D Waves

Before trusting 2D simulations, notice a subtle mathematical fact about PDEs:

- **1D ($p_{tt} = c^2 p_{xx}$):** A compact pulse splits into two sharp travelling waves $f(x - ct) + g(x + ct)$ (d'Alembert's solution) with zero distortion behind the front.
- **3D:** A point flash creates an expanding spherical shell $\frac{f(t - r/c)}{4\pi r}$ that leaves complete silence behind it (**Huygens' principle**).
- **2D:** A point source is physically an infinite line source in 3D. Even in a completely uniform medium, for $\frac{1}{c_0^2}\partial_{tt}G_{2\text{D}} - \nabla^2 G_{2\text{D}} = \delta(\mathbf{x})\delta(t)$, the 2D time-domain Green's function is:
  $$G_{2\text{D}}(r, t) = \frac{H(t - r/c_0)}{2\pi \sqrt{t^2 - (r/c_0)^2}} \quad [\text{s}^{-1}]$$
  where $H$ is the Heaviside step function. Notice two key mathematical facts:
  1. **Trailing wake:** $G_{2\text{D}}$ stays nonzero for **all** $t > r/c_0$—creating a slowly decaying wake behind the wavefront (knowing this prevents mistaking a physical 2D cylindrical wake for a numerical bug).
  2. **Smooth numerical evaluation:** Because $G_{2\text{D}}(r, t - \tau)$ blows up like $(t - \tau - r/c_0)^{-1/2}$ at the wavefront, substituting $s = \sqrt{t - \tau - r/c_0}$ ($d\tau = -2s\,ds$) cancels the singularity identically:
     $$p(r, t) = \frac{1}{\pi} \int_0^{\sqrt{t - r/c_0}} \frac{w(t - r/c_0 - s^2)}{\sqrt{2 r/c_0 + s^2}} \, ds$$
     turning the convolution into a smooth integrand suited to composite Gauss–Legendre quadrature.
### Phasor Extraction & Normal-Incidence Equal-Density Interface Formulas

Writing a steady-state wave at angular frequency $\omega = 2\pi f$ as $p(t) = \operatorname{Re}[P e^{-i\omega t}] = |P|\cos(\omega t - \phi)$ (with $P = |P|e^{i\phi}$) means $p(t) = \frac{1}{2}P e^{-i\omega t} + \frac{1}{2}P^* e^{+i\omega t}$. Multiplying by $e^{+i\omega t}$ (positive exponent!) and averaging over an integer number of periods isolates $P$ with the exact phase sign $+\phi$.

At a flat interface between $c_1$ and $c_2$ under **normal incidence** and **equal density** ($\rho_1 = \rho_2 = \rho_0$), continuity of pressure ($1 + R = T$) and normal pressure gradient ($k_1(1 - R) = k_2 T$ with $k_j = \omega / c_j$) yields:

$$R = \frac{c_2 - c_1}{c_2 + c_1}, \qquad T = 1 + R = \frac{2 c_2}{c_1 + c_2}, \qquad R^2 + \frac{c_1}{c_2} T^2 = 1$$

When $c_2 < c_1$, $R < 0$ (reflected wave flips sign); when $c_2 > c_1$, $R > 0$. If density also jumps ($\rho_1 \ne \rho_2$) or incidence is oblique, $c$ must be replaced by full acoustic impedance $Z = \rho c$ and Snell's law angles.

---

## 3. From Time Domain to Frequency Domain (Helmholtz Equation)

Any linear wave signal can be decomposed into pure oscillations at angular frequency $\omega = 2\pi f$ ($\text{rad/s}$):

$$p(\mathbf{x}, t) = \operatorname{Re}\!\left[ P(\mathbf{x})\, e^{-i\omega t} \right]$$

Because $\frac{\partial}{\partial t} e^{-i\omega t} = -i\omega e^{-i\omega t}$ and $\frac{\partial^2}{\partial t^2} e^{-i\omega t} = -\omega^2 e^{-i\omega t}$, substituting into $\frac{1}{c(\mathbf{x})^2} \frac{\partial^2 p}{\partial t^2} = \nabla^2 p$ removes time derivatives entirely and yields the **Helmholtz equation**:

$$\nabla^2 P(\mathbf{x}) + \frac{\omega^2}{c(\mathbf{x})^2} P(\mathbf{x}) = 0$$

- **Wavenumber:** $k(\mathbf{x}) = \frac{\omega}{c(\mathbf{x})} = \frac{2\pi}{\lambda(\mathbf{x})}$ ($\text{rad/m}$).
- **Wavelength:** $\lambda = \frac{c}{f}$ ($\text{m}$).
- **Why frequency matters for RQ2:** Waves generally cannot cleanly resolve objects much smaller than roughly $\lambda / 2$ (the diffraction limit). Low frequencies (long $\lambda$) penetrate deeply and capture smooth large-scale variations without phase ambiguity, whereas high frequencies (short $\lambda$) resolve sharp details—at the price of finer grids, stronger scattering nonlinearity, and sensitivity to noise and model mismatch.

---

## 4. Finite-Difference Time-Domain (FDTD) & Numerical Stability

Computers cannot evaluate continuous derivatives directly. On a grid $x_i = i\Delta x$, $y_j = j\Delta y$, $t_n = n\Delta t$, Taylor expansions give:

$$f(x + \Delta x) = f(x) + \Delta x f'(x) + \frac{\Delta x^2}{2} f''(x) + \frac{\Delta x^3}{6} f'''(x) + O(\Delta x^4)$$
$$f(x - \Delta x) = f(x) - \Delta x f'(x) + \frac{\Delta x^2}{2} f''(x) - \frac{\Delta x^3}{6} f'''(x) + O(\Delta x^4)$$

Adding them cancels odd-order terms:

$$f''(x) = \frac{f(x+\Delta x) - 2f(x) + f(x-\Delta x)}{\Delta x^2} + O(\Delta x^2)$$

Applying this in $t, x, y$ yields an explicit update computing $p^{n+1}$ from $p^n$ and $p^{n-1}$.

### The Courant–Friedrichs–Lewy (CFL) Condition

Think of the finite-difference stencil as a local communication rule: each time step $\Delta t$, grid point $(i,j)$ only reads neighbors $\Delta x$ and $\Delta y$ away. If the physical wave moves faster than the grid can pass information, instability grows exponentially. Von Neumann (Fourier) stability analysis gives the exact 2D stability bound:

$$c_{\max} \Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \le 1$$

For square cells ($\Delta x = \Delta y$):

$$\frac{c_{\max} \Delta t}{\Delta x} \le \frac{1}{\sqrt{2}} \approx 0.7071$$

### Numerical Dispersion & 1D Magic Time Step (Why Stability $\neq$ Accuracy)

Even when CFL holds, a discrete grid causes different wavelengths to travel at slightly wrong speeds (**numerical dispersion**). High frequencies with fewer grid points per wavelength lag behind. Therefore, keeping errors small requires $\Delta x \le \lambda_{\min} / 10$ to $\lambda_{\min} / 20$.

Notice also a classic pitfall when checking **pure temporal convergence**: in 1D central FDTD, the leading combined dispersion error scales as $(C^2 - 1)\Delta x^2 = c^2\Delta t^2 - \Delta x^2$ (canceling identically at the 1D "magic time step" $C = 1$). Shrinking $\Delta t$ alone while comparing against the *continuous* analytical solution moves away from $C=1$ toward the spatial error floor. To isolate $O(\Delta t^2)$ convergence cleanly, compare FDTD against the **semi-discrete spatial eigenfrequency** $\omega_{\text{semi}} = c \sqrt{\sum_d \left(\frac{2}{\Delta x_d}\sin\frac{k_d \Delta x_d}{2}\right)^2}$.

### How Sponge Absorbing Boundaries Damp Outgoing Waves

To approximate an unbounded medium without reflections from artificial box walls, a **sponge layer** adds a smooth friction-like term $\sigma(\mathbf{x}) \frac{\partial p}{\partial t}$ inside an outer padding frame:

$$\frac{1}{c(\mathbf{x})^2}\left(\frac{\partial^2 p}{\partial t^2} + \sigma(\mathbf{x})\frac{\partial p}{\partial t}\right) = \nabla^2 p + s_p(\mathbf{x}, t)$$

In the interior, $\sigma = 0$, so wave physics is completely unaltered. Inside the sponge, $\sigma$ ramps up smoothly as $\sigma_{\max} (d / L_s)^p$ ($p = 3$ by default) so waves enter with minimal reflection before decaying exponentially ($\sim e^{-\int \sigma/(2c)\,dx}$). Discretising $\partial_t p$ with centered differences $(p^{n+1} - p^{n-1})/(2\Delta t)$ preserves the exact $C \le 1$ CFL stability limit for any $\sigma \ge 0$. Because scalar damping scales relative to frequency as $\sigma / \omega$, sponge layers require $\sim 2\text{–}4\lambda_0$ of padding and are much cleaner in 2D (where cylindrical spreading already weakens outgoing waves) than in 1D.

---

## 5. The Inverse Problem: Linear Algebra Meets PDEs

*(See [inverse-problem-formulation.md](inverse-problem-formulation.md) for the Phase 2.1–2.2A specification of squared-slowness contrast $m(\mathbf{x}) = (c_0/c(\mathbf{x}))^2 - 1$, complex $e^{-i\omega t}$ phasor residuals $J_{\text{LS}} = \frac{1}{2}\sum |r_j|^2 = \frac{1}{2}\sum \overline{r_j}r_j$, inverse-std amplitude weighting, and circular complex Gaussian NLL $\|r\|_2^2/(2\sigma_{\text{comp}}^2)$.)*

Write the measurement process compactly as:

$$y = F(m) + \varepsilon$$

- $m \in \mathbb{R}^N$: discrete vector of unknown medium values (e.g. $1/c^2$ at every pixel).
- $y \in \mathbb{R}^M$: stacked sensor measurements (often $M \ll N$ or limited aperture).
- $F$: nonlinear PDE forward map solving the wave equation and extracting sensor traces.

### Why Naive Inversion Fails (Ill-Posedness)

Linearizing around a baseline $m_0$ gives $F(m_0 + \delta m) \approx F(m_0) + J \delta m$, where $J = \frac{\partial F}{\partial m}$ is the $M \times N$ Jacobian matrix. Studying $J$ via **Singular Value Decomposition (SVD)** ($J = U \Sigma V^T$) reveals why inversion explodes under noise: many singular values $\sigma_k$ decay rapidly toward zero! Inverting tiny $\sigma_k$ multiplies measurement noise $\varepsilon$ by $1/\sigma_k \gg 1$.

### Regularisation

To tame small singular values, we add prior preference for plausible media (Tikhonov regularisation):

$$\min_m \; \frac{1}{2}\|F(m) - y\|_2^2 + \frac{\lambda}{2}\|L m\|_2^2$$

- If $L = I$, large amplitudes are penalised.
- If $L = \nabla$ (finite-difference gradient), oscillatory artifacts are smoothed.
- If we use Total Variation ($\lambda \|\nabla m\|_1$), sharp object edges can be preserved better than $L_2$ smoothing.

### How Do We Compute $\nabla_m J(m)$ Without Perturbing Every Pixel? (Adjoint-State Method)

If there are $N = 10{,}000$ grid pixels, finite-differencing each pixel would need $10{,}001$ wave simulations per iteration! Instead, the **adjoint-state method** (an application of Lagrange multipliers and integration by parts / matrix transpose $J^T r$) computes the **entire** $10{,}000$-dimensional gradient using only **two** wave simulations per source:
1. Solve the **forward wave equation** from source to sensors to get the residual $r = F(m) - y$.
2. Inject the residual $r$ backward in time (or complex-conjugated in frequency domain) from the **sensors** as an **adjoint wavefield** $p^\dagger$.
3. Correlate $p$ and $p^\dagger$ everywhere in the domain to find where changing $c(\mathbf{x})$ best reduces sensor mismatch!

---

## 6. Bayesian Uncertainty & Optimal Experimental Design

Instead of a single point estimate $\hat{m}$, Bayes' theorem describes a probability distribution over plausible media:

$$p(m \mid y) = \frac{p(y \mid m)\, p(m)}{p(y)} \propto \exp\!\left( -\frac{1}{2}\|F(m) - y\|_{\Sigma_\varepsilon^{-1}}^2 - \frac{1}{2}(m - m_0)^T \Gamma_{\text{prior}}^{-1} (m - m_0) \right)$$

Near the Maximum A Posteriori (MAP) estimate $m_{\text{MAP}}$, a second-order Taylor approximation (**Laplace approximation**) models the posterior as Gaussian $\mathcal{N}(m_{\text{MAP}}, \Gamma_{\text{post}})$ with posterior covariance:

$$\Gamma_{\text{post}} \approx \left( J^T \Sigma_\varepsilon^{-1} J + \Gamma_{\text{prior}}^{-1} \right)^{-1}$$

Diagonal entries of $\Gamma_{\text{post}}$ give a spatial **uncertainty map** (variance at each pixel). This directly connects to **RQ1** and **RQ2**:
- **A-optimal / Expected Variance Reduction:** pick the next sensor location $\mathbf{x}_r$ or frequency $f$ that minimizes $\operatorname{tr}(\Gamma_{\text{post}}^{\text{new}})$.
- **D-optimal / Mutual Information:** pick the design maximizing $\log \det(\Gamma_{\text{post}}^{-1})$, corresponding to maximum information gain about $m$.
- **Critical caveat:** Under **RQ3** physical-model mismatch, $F$ is biased, so $\Gamma_{\text{post}}$ can become **overconfident** unless model discrepancy is explicitly accounted for!
