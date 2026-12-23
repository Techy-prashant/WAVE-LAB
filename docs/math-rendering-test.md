# Mathematical Rendering Verification Page

This page verifies that all core **WAVE-LAB** mathematical expressions render cleanly in both **inline** and **display** modes under GitHub Markdown (MathJax allowlist) and JupyterLab, using only supported LaTeX macros.

---

## 1. Acoustic Wave Equation

Inline: $\frac{\partial^2 p}{\partial t^2} = c^2\nabla^2 p$.

Display:

$$
\frac{\partial^2 p}{\partial t^2} = c^2\nabla^2 p
$$

## 2. Time-Harmonic Pressure

Inline: $p(\mathbf{x}, t) = \mathrm{Re}\left[P(\mathbf{x})e^{-i\omega t}\right]$.

Display:

$$
p(\mathbf{x}, t) = \mathrm{Re}\left[P(\mathbf{x})e^{-i\omega t}\right]
$$

## 3. Helmholtz Equation

Inline: $\nabla^2 P + k^2 P = -S_p$.

Display:

$$
\nabla^2 P + k^2 P = -S_p
$$

## 4. Squared-Slowness Parameterisation

Inline: $m(\mathbf{x}) = \left(\frac{c_0}{c(\mathbf{x})}\right)^2 - 1$.

Display:

$$
m(\mathbf{x}) = \left(\frac{c_0}{c(\mathbf{x})}\right)^2 - 1
$$

## 5. Inverse Problem

Inline: $y = F(m) + \epsilon$.

Display:

$$
y = F(m) + \epsilon
$$

## 6. Regularised Objective

Inline: $m^* = \arg\min_m \left[\frac{1}{2}\|F(m)-y\|_2^2 + \lambda\|Lm\|_2^2\right]$.

Display:

$$
m^* = \arg\min_m \left[\frac{1}{2}\|F(m)-y\|_2^2 + \lambda\|Lm\|_2^2\right]
$$

## 7. CFL Stability Condition

Inline: $c_{\max}\Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \leq 1$.

Display:

$$
c_{\max}\Delta t \sqrt{\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}} \leq 1
$$
