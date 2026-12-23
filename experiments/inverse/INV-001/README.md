# INV-001 — Blind Heterogeneous Acoustic Inclusion Benchmark

**Status:** Published (measurements and acquisition metadata only; **CC BY 4.0**).

To preserve blind benchmark integrity and avoid the inverse crime, the true medium field (`ground_truth.npz`), hidden inclusion geometry (`ground_truth_metadata.json`), and target-specific generator script are **withheld** in the private research workspace.

## Public Dataset Files

| File | Purpose | License |
|---|---|---|
| `config.json` | Acquisition geometry, forward/reconstruction grid metadata, noise statistics, non-inverse-crime differences | CC BY 4.0 |
| `reconstruction_data.npz` | `y_clean`, `y_noisy`, `y_background_clean`, `source_phasors`, source/sensor coordinates, ROI bounds | CC BY 4.0 |

## Acquisition & Non-Inverse-Crime Specification

- **Background Medium:** $0.20\text{ m} \times 0.20\text{ m}$ water ($c_0 = 1500\text{ m/s}$, constant density $\rho_0 = 1000\text{ kg/m}^3$).
- **Forward Data-Generation Grid:** $401 \times 401$ interior ($\Delta x_{\text{fwd}} = 0.5\text{ mm}$, $30\text{ PPW}$ at $100\text{ kHz}$), $491 \times 491$ with $45$-cell sponge (`power=3.0, alpha=6.0`), CFL safety `0.75`.
- **Intended Reconstruction Grid:** $101 \times 101$ interior ($\Delta x_{\text{rec}} = 2.0\text{ mm}$, $4\times$ coarser than the forward data-generation grid), ROI $[0.035, 0.165]^2\text{ m}$ ($4225$ unknown contrast parameters $m = (c_0/c)^2 - 1$).
- **Sources & Sensors:** $8$ sources and $16$ sensors on a concentric ring $r = 0.08\text{ m}$ centered at $(0.10, 0.10)\text{ m}$; Ricker excitation $f_0 = 100\text{ kHz}$, $T = 0.20\text{ ms}$.
- **Noise Model:** Circular complex Gaussian noise, target $\text{SNR} = 25.0\text{ dB}$, realized $\text{SNR} = 25.54\text{ dB}$, `seed = 42`.
- **Scattered-Field Ratio:** $\|y_{\text{clean}} - y_{\text{bg}}\|_2 / \|y_{\text{bg}}\|_2 = 0.1407$ ($14.1\%$).
