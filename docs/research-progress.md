# WAVE-LAB Research Progress: Phase 2.2B–2.6.1

**Research checkpoint:** Phase 2.6.1  
**Active research workspace commit:** `632d57b`  
**Validation:** 88 tests passed  
**Date:** December 2026

> **Release boundary:** This report summarises work completed in the active research workspace. The public `Techy-prashant/WAVE-LAB` repository remains a curated code snapshot through Phase 2.2A. Later implementation files, experiment runners, and raw result artifacts have not yet all been mirrored into this public repository. Therefore, this report is a research-status record, not a claim that every result can already be reproduced from this public checkout.

## 1. What has been built and investigated

### Phase 2.2B–2.3: First inverse reconstruction
- Implemented zero-order and gradient Tikhonov regularisation and smooth-TV regularisation.
- Implemented a coarse-grid parameter basis with bilinear prolongation and its exact transpose.
- Implemented a sparse frequency-domain Helmholtz forward operator, source/sensor interpolation, and LU factorisation reuse.
- Implemented discrete adjoint-state gradients and bounded L-BFGS-B optimisation.
- Verified regularisation gradients, adjoint dot products, and full-objective directional derivatives.
- Established a first inverse reconstruction on the synthetic `INV-001` benchmark, while documenting its limitations: sparse measurements, phase cycle skipping, and forward-model dispersion mismatch.

### Phase 2.4: Multi-frequency continuation and uncertainty
- Compared single-frequency, joint multi-frequency, sequential, reverse-sequential, and hybrid continuation strategies.
- Implemented a reduced-space Laplace approximation with Hessian conditioning and propagated uncertainty.
- In the seed-42, 25 dB benchmark, relative squared-slowness error was 1.3973 at 100 kHz alone, 0.5142 at 40 kHz alone, and 0.4949 for joint 40/60/100 kHz inversion.
- Noise and sensor-density sweeps showed that performance depends strongly on frequency, aperture sampling, and noise; more frequencies or sensors are not automatically a guarantee of better reconstruction.

### Phase 2.5: Model mismatch and robust inversion
- Investigated background sound-speed bias, sensor-position jitter, source calibration errors, and attenuation mismatch.
- Tested variable-projection source calibration and Huber-robust data fitting.
- Across ten repeated trials, Huber inversion achieved mean relative error 0.4477 ± 0.0207 in the idealised condition, compared with 0.4949 ± 0.0216 for standard inversion.
- Under global source amplitude/phase error, variable-projection calibration improved mean error relative to standard inversion.
- Found that sparse 4×8 acquisition can be highly fragile to sensor-position uncertainty; the 8×16 configuration was substantially more stable in the tested benchmark.

### Phase 2.6: Reproducibility, identifiability, and independent validation
- Reproduced recorded Phase 2.4 benchmark outputs from their original configurations.
- Repeated robust-inversion comparisons across ten independent seeds.
- Audited local Jacobian rank and nuisance-parameter correlations.
- Corrected and validated the attenuation derivative using dot-product and Taylor tests.
- Evaluated uncertainty calibration on held-out trials, separating calibration and evaluation seeds.
- The identifiability results support local identifiability for the tested configuration; they do not prove global uniqueness of the nonlinear inverse problem.

### Phase 2.6.1: Validation corrections and Phase 3 gate
- Corrected the attenuation benchmark's points-per-wavelength label and identified an undersized sponge layer as the source of a low-frequency convergence limitation. A wider sponge restored measured 40 kHz convergence orders to approximately 1.95–1.96.
- Verified the bias–variance decomposition numerically: MSE = variance + squared bias to floating-point precision.
- Found that deterministic reconstruction bias is a major source of error. In the ideal held-out condition, mean absolute bias was 0.0344 while empirical standard deviation was 0.0203.
- Pointwise coverage exposed local failures near high-bias inclusion boundaries that aggregate spatial coverage can hide.
- Demonstrated that uniform scalar uncertainty inflation cannot change sensor rankings. Phase 3 therefore needs spatially and geometrically structured uncertainty or mismatch modelling.

## 2. Selected quantitative results

| Investigation | Result | Interpretation |
|---|---:|---|
| 100 kHz only, seed 42, 25 dB | Relative error 1.3973 | High-frequency-only inversion was cycle-skipping limited in this benchmark |
| 40 kHz only, seed 42, 25 dB | Relative error 0.5142 | Lower frequency provided a better basin of attraction |
| Joint 40/60/100 kHz, seed 42, 25 dB | Relative error 0.4949 | Joint multi-frequency inversion improved on the 100 kHz-only case |
| Huber inversion, 10 seeds | 0.4477 ± 0.0207 | Robust loss improved the tested repeated-trial mean |
| Attenuation convergence, widened sponge | Order 1.95–1.96 at 40 kHz | Boundary treatment was important to the convergence result |
| Phase 2.6.1 validation suite | 88 passed | Active research workspace test suite passed |

Relative reconstruction errors are benchmark-specific and should not be generalised beyond the stated synthetic setup.

## 3. What we learned

1. **Frequency choice matters:** A lower frequency can reduce phase cycle skipping and produce a better starting reconstruction, while multi-frequency inversion can improve the final result.
2. **Model mismatch is structured:** Background-speed bias, sensor jitter, and source calibration errors affect the reconstruction in different ways.
3. **Robust losses help, but do not solve everything:** Huber fitting improved repeated-trial performance in the tested settings, but it does not remove all modelling bias.
4. **Uncertainty is not the same as accuracy:** A local covariance estimate can be numerically well behaved while the reconstruction remains systematically biased.
5. **Spatial diagnostics matter:** Average coverage can conceal local under-coverage at important boundaries.
6. **Local identifiability is not global uniqueness:** Full local Jacobian rank is useful evidence, but it is not a proof that no other medium produces similar measurements.

## 4. Current limitations

- Experiments are synthetic; no physical hardware measurements have been incorporated.
- The primary time-domain model is constant-density scalar acoustics. Variable-density acoustics remains gated until its staggered-grid formulation and validation are completed.
- The current uncertainty analysis is local and does not fully represent nonlinear multimodality or all forms of model discrepancy.
- Reconstruction bias remains significant, especially near inclusion boundaries.
- No adaptive sensor/frequency design algorithm has yet been implemented or validated.
- The public code snapshot does not yet contain all later research implementations and experiment outputs.

## 5. Phase 3: Experimental design

**Main question:** Can a fixed budget of acoustic measurements be allocated across sensor positions and frequencies to improve held-out reconstruction accuracy, while remaining robust to uncertain sensor locations and background sound speed?

The first benchmark should compare:
- Uniform acquisition.
- Random acquisition over repeated seeds.
- Nominal Fisher-information design.
- Expected-information design under acquisition uncertainty.
- Worst-case robust design under bounded mismatch.

Use a fixed total measurement budget, the same phantom and reconstruction parameterisation, and separate design/calibration/evaluation seeds. Judge designs using held-out reconstruction error, localisation error, computational cost, and failure rate—not information scores alone.

## 6. Candidate research questions beyond Phase 3

These are hypotheses for investigation, not claims of being unprecedented. A targeted literature review is required before making novelty claims.

### A. Calibration-aware measurement budgeting
When should an imaging system spend a measurement on a reference/background observation rather than on another object-scattering observation? Can jointly allocating calibration and imaging measurements reduce reconstruction error under uncertain source gains, sensor coordinates, and background sound speed?

### B. Bias-aware sensor placement
Can sensor geometry be selected to reduce spatially structured reconstruction bias, particularly near material boundaries, rather than simply minimising a local covariance trace?

### C. Model-mismatch diagnosis from residual structure
Can the spatial, frequency, and source-wise pattern of complex residuals distinguish background-speed error, attenuation mismatch, source calibration error, and missing density contrast? Can this diagnosis select which physical model should be tested next?

### D. Cycle-skipping-aware frequency selection
Can frequency selection use a measurable phase-ambiguity or cycle-skipping risk indicator, instead of relying only on nominal Fisher information, to choose a safer continuation path?

### E. Failure-aware sensor networks
How much sensor redundancy is needed for reliable reconstruction when some sensors are displaced, noisy, or unavailable? Can robust acquisition designs degrade gracefully rather than fail abruptly?

## 7. Research integrity rules

- Do not claim global uniqueness from local Jacobian rank.
- Do not claim a design is optimal from nominal A-optimal or D-optimal scores alone.
- Do not compare acquisition strategies with unequal measurement budgets.
- Do not use evaluation ground truth during design or hyperparameter selection.
- Report negative results, failed convergence, and pointwise coverage failures.
- Separate code included in the public release from results produced in the active research workspace.
- Make novelty claims only after a documented literature review.

