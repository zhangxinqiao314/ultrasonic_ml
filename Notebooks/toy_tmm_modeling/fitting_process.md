# Fitting the transfer matrix model to ultrasonic data

This document explains how `TMMFitter` (`src/ultrasonic_ml/models/tmm_fitter.py`) fits layer properties to measured waveforms. The TMM theory and notation are in [summary.md](summary.md). A runnable example is in [frequency_sweep_fit.ipynb](frequency_sweep_fit.ipynb).

## 1. Goal

We have waveforms from a sweep of transducer settings (the toy dataset sweeps `transducerFrequency` from 0.75 to 3.73 MHz in 150 steps). Each sweep point has four channels:
- transmission forward
- echo forward
- transmission reverse
- echo reverse

We want:
- **material properties** of one or two layers in the stack: sound speed $c$, density $\rho$ (so impedance $Z=\rho c$), attenuation $\alpha$ and, optionally, thickness $d$
- a **frequency surrogate**: how $\alpha$ and $c$ change with frequency
- **CPU and GPU** support with the same code

## 2. Approach: physics-based inverse fit

The TMM is the forward model. It is written in PyTorch (`TransferMatrixModel`, `src/ultrasonic_ml/models/tmm.py`), so it is differentiable and runs on `device='cpu'` or `'cuda'`. The unknowns are found by minimizing the misfit between simulated and measured waveforms with gradient descent (Adam, with an optional L-BFGS polish). All sweep points are fitted together in one batch.

Why not deep learning or scikit-learn?
- There are only about 150 waveforms per channel, and the physics is known. A neural network would have to learn the TMM from a large simulated dataset, and its outputs would not be guaranteed to be physically consistent.
- scikit-learn regressors don't contain the forward model and don't run on GPU.
- Deep learning becomes useful later as *amortized inference*: train a network on TMM simulations (generated on the GPU with this model) to map a waveform directly to parameters, which is fast enough for full 151×31 scans. The fitter here would then provide labels and validation.

## 3. Pipeline overview

```
SQLite sweep file
   │  SweepData.from_sqlite: read waveforms (mV), time (ns → s), sweepParams;
   │  sort by sweep value; Butterworth bandpass (sosfiltfilt); crop
   ▼
SweepData  y[B, C, N] (bandpassed), raw[B, C, N], time[N], sweep_values[B]
   │
   ▼
TMMFitter(model, data, fit_layers, tie, fit_params, device, dtype)
   │  1. loss mask: saturated samples (+ guard), echo main bang, fit windows
   │  2. source initialization by matched filtering
   │  3. Stage A: per-frequency fit           ─┐
   │  4. Stage B: frequency surrogate          ├─ FitResult per stage
   │  5. Stage C: joint fit with surrogate    ─┘
   ▼
apply_to_model()  → freeze fitted layers, then fit the next one or two layers
```

## 4. Data preparation (`SweepData`)

- **Reading**: `SweepData.from_sqlite(path, channels='all', crop=(0, 4000))` reads the file with `AcousticSQlite` and parses `sweepParams` itself. It does not use `AcousticsSweepDatabase`, which is not finished. `transducerFrequency` is converted from MHz to Hz. Use `SweepData.from_arrays(...)` for data already in memory, e.g. read from an h5 file later.
- **Bandpass**: the same Butterworth filter as `AcousticDatabase.setup_preprocessed_data`. It is 3rd order, 2–100 MHz (`lower_fs_coeff = 1/250`, `upper_fs_coeff = 1/5` of $f_s$ = 500 MHz), applied forward and backward with `sosfiltfilt`. The filter is applied to the full record before cropping, to avoid edge effects. The settings live in `AcquisitionConfig`; the `tmm_config.py` docstring maps every setting to its acquisition parameter.
- **Raw waveforms are kept** to detect saturated samples. Saturation happens in the scope, before any filtering.
- **Crop**: the first 8 µs (4000 samples) hold all the signal in the toy data and make the fit 2.5× faster.

## 5. Forward model

For sweep point $b$, direction $d$ (forward/reverse) and channel $ch$:

$$
x_{bd}(t) = A_{bd}\, e^{-(t-t_{0,bd})^2 / 2\sigma_{bd}^2} \cos\!\big(2\pi f_{c,bd}(t-t_{0,bd}) + \varphi_{bd}\big)
$$

$$
\hat y_{b,ch}(t) = g_{ch} \; \mathcal{F}^{-1}\!\Big[\, H_{ch}(f;\ \text{layers}) \; e^{-i\,k_{ch}\,\theta_d(f)} \; |H_{bp}(f)|^2 \; \mathcal{F}[x_{bd}](f) \Big]
$$

- **Source** $x_{bd}$: a Morlet (Gabor) pulse with its own amplitude, centre frequency, width, arrival time and phase for every sweep point and direction. It absorbs the pulser, transducer and electronics response, which we don't model.
- **Stack response** $H_{ch}$: $1/T_{11}$ for transmission and $T_{21}/T_{11}$ for echo. The reverse direction uses the reversed stack.
- **Half-space phase** $\theta_d(f) = \phi_{0,d} + 2\pi f \tau_{0,d}$, with $k_{ch} = 1$ for transmission and $2$ for echo.
  - The input medium is a half-space (the transducer) whose reference plane is unknown, so its propagation matrix is replaced by $\Phi = \mathrm{diag}(e^{i\theta}, e^{-i\theta})$ (derivation in [summary.md](summary.md#half-space-phase-shift)).
  - Transmission picks up $e^{-i\theta}$ and the echo $e^{-2i\theta}$. A per-sweep source phase therefore cannot absorb it, so one $\phi_0$ per direction is fitted, shared by all sweep points.
  - The delay $\tau_0$ is off by default (`fit_half_space_delay=False`) because it is nearly degenerate with the source arrival time $t_0$.
- **Bandpass** $|H_{bp}|^2$: the zero-phase frequency-domain equivalent of `sosfiltfilt`, so the simulation is filtered exactly like the data. It matches `sosfiltfilt` to about 4e-7 relative.
- **Echo gain** $g_{ch}$: one scalar shared by both echo channels ($g = 1$ for transmission).
- **Frequency dependence of each layer** is evaluated at every FFT bin:
  - attenuation $\alpha(f) = \alpha_0 (|f|/f_{ref})^n$
  - in stage C, a sound speed $c(f)$ from the Kramers–Kronig relation (Szabo, 1994): $1/c(f) = 1/c_0 + \frac{\alpha_0}{2\pi f_{ref}}\tan\!\big(\tfrac{n\pi}{2}\big)\big((f/f_{ref})^{n-1} - 1\big)$
- **Numerical stability**: the transfer matrix is computed with the growing factors $e^{(ik+\alpha)d}$ factored out (`_scaled_transfer_matrix`), so strongly attenuating layers and high frequencies cannot overflow.

**Voltage cutoff for generated waveforms.** `TransferMatrixModel.voltage_cutoff` clips a simulated waveform at $\pm$`voltageRange`/2 (±1000 mV for the toy data), as the oscilloscope does. `fitter.predict(bandpass=False, cutoff=True)` returns what the scope would record. The loss itself does not clip; it masks the saturated samples instead (next section).

## 6. Loss and masking

$$
\mathcal{L} = \sum_{ch} w_{ch}\ \underset{b}{\mathrm{mean}} \frac{\lVert m_{b,ch} \odot (\hat y_{b,ch} - y_{b,ch}) \rVert^2}{\lVert m_{b,ch} \odot y_{b,ch} \rVert^2} \;+\; \lambda \cdot \text{smoothness}
$$

- **Normalized misfit**: every waveform counts equally, whatever its amplitude. A value of 1 is no better than predicting zero; the noise floor at 1% noise is about 0.01.
- **Mask** $m$:
  - **Saturated samples**: $|$raw$| \ge$ clip level $(1 - 10^{-3})$, widened by a guard band (default 0.3 µs) because the bandpass smears them.
  - **Echo main bang**: the pulser drive and switching edges jump by hundreds of mV within tens of ns, while a few-MHz acoustic signal changes by a few mV per sample. The main bang ends at the last jump larger than 0.2 × clip level within 50 ns, searched over the first 5 µs, plus the guard. In the toy data this gives 2.8–3.1 µs for all 300 echo traces and never triggers on transmission. Override it with `echo_start=<seconds>`.
  - **Fit windows**: optional per channel (`fit_window={'voltage_echo_forward': (t0, t1)}`).
- **Smoothness**: the mean squared second difference across the sweep of every source parameter (normalized to its bounds, with the phase as $(\cos\varphi, \sin\varphi)$), and of the stage A material values. Default $\lambda$ = 1e-2. This stops the per-sweep parameters from fitting noise.
- **Envelope loss** (optional, `envelope_fraction`): the misfit of Hilbert envelopes for the first part of a stage, as protection against cycle skipping. With the matched-filter initialization it is not needed and is off by default.

## 7. Parameters, bounds and step sizes

- **Choosing layers**: `fit_layers` selects them; every other layer is a frozen tensor. Fit **one or two materials at a time**.
- **Ties**: `tie={3: 1}` makes layer 3 use layer 1's fitted values (two identical wear plates).
- **Bounds**: each fitted quantity is a `FitParam(value, lower, upper, fit)` (defaults in `default_fit_params`; override with `fit_params={layer: {...}}`).
  - The fitter works with an unbounded raw variable $u$, mapped as $v = \text{lower} + (\text{upper}-\text{lower})(\tanh u/2 + 1/2)$, the same bounded activation as `morlet_fitter.py`.
  - Thickness is fixed by default: it is degenerate with $c$ in the time of flight.
  - For a half-space only $Z$ matters, so fit its density and fix $c$.
- **Learning rates from physical step sizes.** Adam moves each raw parameter by about `lr` per step regardless of gradient size, so one global `lr` would move $t_0$ (range of about 11 µs) by a third of a period per step and break the phase alignment. Each parameter group therefore gets `lr = step / ((upper − lower)/2)`. Each step decays with a cosine schedule.

  | Parameter | Initial step per iteration |
  |---|---|
  | $c$ | 0.3% |
  | $\rho$ | 0.5% |
  | $d$ | 0.2% |
  | $\alpha_0$ | 1% or 1 Np/m |
  | $n$ | 0.01 |
  | $t_0$ | 1 ns |
  | $f_c$ | 10 kHz |
  | $\sigma$ | 3 ns |
  | phases ($\varphi$, $\phi_0$) | 0.02 rad |

  `lr_scale` multiplies all of them.

## 8. Source initialization (matched filtering)

Every fit starts from a data-driven guess for the per-sweep sources. Because the model is linear in $A e^{i\varphi}$:

$$
\hat y = p\, s_{\cos}(t-\tau) + q\, s_{\sin}(t-\tau), \qquad p = A\cos\varphi,\ q = -A\sin\varphi
$$

where $s_{\cos}$ and $s_{\sin}$ are the stack responses to the phase-0 and phase-$(-\pi/2)$ pulses.

1. Take $f_c \in \{0.7, 0.85, 1, 1.15, 1.3\} \times$ the measured spectral centroid and $\sigma \in \{0.2, 0.3, 0.45, 0.65, 0.9\}$ µs.
2. For each grid point, cross-correlation gives the best delay $\tau$ (hence $t_0$), $p$ and $q$ in closed form.
3. Keep the grid point with the highest matched energy, per sweep point and direction.
4. Use **transmission channels only** when available. The echo gain is unknown and the echo carries electrical residue; using the echo here locked $t_0$ onto the 2.7 µs drive edge.

This brings the starting misfit down to about 0.1–0.2 on synthetic data.

## 9. The three stages

### Stage A: per-frequency fit (`stage_a_per_frequency`)
- Every sweep point gets its own $c$, $\rho$ and $\alpha$ for the fitted layers.
- $\alpha$ is constant within a pulse ($n = 0$) and there is no dispersion.
- Sources, the echo gain and the half-space phase are fitted at the same time.
- Default: 500 Adam epochs.
- Output: the material table has one row per sweep point, with $f_c$ (the fitted source centre frequency). This gives a *non-parametric* view of how the properties change with frequency and serves as a check on the surrogate.

### Stage B: frequency surrogate (`stage_b_surrogate`)
Summarizes stage A into the physical model of each fitted layer, with weights $1/\text{loss}$ per sweep point:
- $f_{ref}$ = weighted median of $f_c$.
- $n$ comes from a weighted log-linear fit of $\alpha(f_c)$, but only if the $f_c$ values spread by more than 10% and the estimate stays inside the bounds. Otherwise the prior $n$ is kept and stage C determines it.
- $\alpha_0$ = weighted median of $\alpha_b (f_{ref}/f_{c,b})^n$.
- $c_0$ = weighted median of $c_b$, corrected to $f_{ref}$ with the Kramers–Kronig term.
- $\rho$ and $d$ = weighted medians.

No optimization happens in this stage; it only provides the starting point for stage C.

### Stage C: joint fit (`stage_c_joint`)
- One set of material parameters is shared by all sweep points.
- $\alpha(f)$ and $c(f)$ (with dispersion) are applied at every FFT bin.
- $n$ is fitted by default (`fit_power=True`). The frequency dependence comes from the full bandwidth of every pulse, not from the nominal sweep value.
- Default: 1500 Adam epochs, then optional L-BFGS (`lbfgs_steps`).
- Output: `result.surrogate[layer]` = $\{c_0, \rho, d, \alpha_0, n, f_{ref}\}$ and `result.half_space`.
- `result.surrogate_curves(f)` evaluates $c(f)$ and $\alpha(f)$.

## 10. Fitting the stack layer by layer

```python
fitter = TMMFitter(model, data, fit_layers=[1, 3], tie={3: 1})     # step 1: wear plates
fitter.fit()
fitter.apply_to_model()                                            # write values + half-space phase into model

fitter = TMMFitter(model, data, fit_layers=[0, 1], tie={3: 1, 4: 0},   # step 2: backing Z + wear plates
                   fit_params={0: {'sound_speed': FitParam(4350, 4000, 5000, fit=False),
                                   'alpha0': FitParam(0, 0, 1, fit=False)}})
fitter.fit()
```

For a battery stack: fit the outer layers (steel, couplant) on a reference measurement first and freeze them. Then fit the cell layers one or two at a time, using `fit_window` to isolate the echoes from those layers.

## 11. CPU and GPU

- `device='cuda'` with `dtype='float32'`: consumer RTX GPUs run float64 at about 1/64 speed.
- `device='cpu'` with `dtype='float64'`.
- Both give the same parameters (synthetic test: identical to about 7 digits; toy data: 3–4 digits).

| Toy data, 150 sweep points × 4 channels × 4000 samples, stages A+B+C | Time |
|---|---|
| RTX 5070 Ti, float32 | 17–18 s |
| CPU, float64 | 100 s |

## 12. Validation

**Synthetic data**: 40 sweep points, direct-contact stack, wear plate $c$ = 2600 m/s, $\rho$ = 2100 kg/m³, $\alpha$ = 120 Np/m at 2.25 MHz, $n$ = 1.3, dispersion on, 1% noise, started from the default guesses.

| Quantity | Error |
|---|---|
| $c$ | 0.01–0.3% |
| $\rho$ | 2–3% |
| $\alpha$ near $f_{ref}$ | about 1% |
| $\alpha$ at the band edges (1.5 / 3 MHz) | up to 14% |
| $n$ | 1.09–1.10 vs 1.3 (weakly identifiable, see §13) |
| half-space phase | 0.36 / −0.35 rad vs 0.4 / −0.3 |
| final misfit | 0.008–0.016 (at the noise floor) |

**Toy data** (`transducer_transducer_sweep_frequency.sqlite3`), wear plates + backing with the half-space phase:

| Quantity | Value |
|---|---|
| Wear plate $c$ | ≈ 2600 m/s |
| Wear plate $\rho$ | ≈ 2480 kg/m³ |
| Wear plate $Z$ | ≈ 6.4 MRayl |
| Wear plate $\alpha$ | ≈ 88 Np/m at 2.29 MHz |
| Wear plate $n$ | ≈ 1.1 |
| Backing $Z$ | ≈ 10.3 MRayl |
| Half-space phase | −0.91 rad (forward), −0.70 rad (reverse); the two-step workflow in the notebook ends at −1.18 / −1.07 rad, so it is only loosely constrained here |
| Misfit, transmission | 0.13–0.17 |
| Misfit, echo | 0.11–0.13 |

The first arrivals and early reverberations match at every sweep frequency. What remains is mostly late periodic structure after about 2 µs that the 5-layer stack doesn't contain. The wear-plate $c$ and $n$ changed noticeably when the half-space phase was added (from 2750 m/s and 1.5), so treat them as uncertain until the wear-plate thickness is known.

## 13. Identifiability and caveats

- **$c$ vs $d$**: only $d/c$ is measured by the time of flight. Reverberation spacing and reflection amplitudes (through $Z$) separate them only partly. Fix $d$ when it is known.
- **Attenuation vs source**: a free source amplitude and spectrum per sweep point can mimic an attenuation level and slope. $\alpha$ is mainly constrained by the decay of reverberations and by echo/transmission ratios. Thin layers (here about 0.7 mm in total, $\alpha d \approx$ 0.06 Np) constrain $\alpha$, and especially $n$, poorly.
- **The sweep barely changes the probing frequency**: the received spectrum peaks near 2.25 MHz for every `transducerFrequency` ≥ 1.4 MHz, because the transducers' bandwidth dominates. The frequency surrogate is therefore informed by the 1.5–3 MHz in-band content, and extrapolating outside that band is not supported by the data.
- **The echo is weak in the toy data**: after the masked main bang (about 3 µs) the echo is nearly empty. That limits what constrains the echo gain and the half-space phase.
- **The 2 MHz high-pass sits inside the 2.25 MHz band**: the fitter models the same filter, so the fit is consistent, but signal below 2 MHz is lost. A lower `lower_fs_coeff` keeps more of it; apply the same setting to the data and the model through `AcquisitionConfig`.
- **Local minima**: phase-sensitive fits can skip cycles. The matched-filter initialization and the small physical step sizes are what keep the fit in the right basin. If results look wrong, check `fitter.plot_fits` and `fitter.plot_sources` (look for jumps in $t_0$) first.

## 14. Diagnostics

| Call | Shows |
|---|---|
| `fitter.plot_history()` | loss per epoch for each stage |
| `fitter.plot_fits(sweep_values=[...])` | measured vs fitted waveforms, masked regions shaded |
| `fitter.plot_residual_map(channel)` | residual over sweep value × time |
| `fitter.plot_sources()` | fitted source parameters across the sweep (should be smooth) |
| `fitter.plot_surrogate()` | $c(f)$ and $\alpha(f)$ from stage C, with stage A points |
| `result.params_table()`, `result.source_table()`, `result.half_space` | fitted numbers |
| `result.save(path)` / `FitResult.load(path)` | JSON round trip |
