# Fitting the transfer matrix model to ultrasonic data

This document covers how layer properties and defects of a solid-state battery (SSB) are fitted to measured waveforms with the transfer matrix model (TMM). The TMM theory and notation are in [summary.md](summary.md).

- **Part 1: Experimental data collection.** What to measure: reference waveforms, then the cell layer by layer.
- **Part 2: Fitting process and objects.** A diagram of the process, the code objects and how they connect, and the fitting method.
- **Part 3: Glossary and field practices.** Terms, theorems and standard practices to look up references for.

Runnable examples: [frequency_sweep_fit.ipynb](frequency_sweep_fit.ipynb) (transducer sweep). Interactive viewers: `ultrasonic_ml.viz.tmm_viewers`.

---

# Part 1: Experimental data collection

## 1.1 Measurement stack

```
 Transducer A                                                                Transducer B
 ┌─────────┬────────┬───────────────┬────────────────┬───────────────┬────────┬─────────┐
 │WearPlate│ rubber │  steel rod    │      cell      │   steel rod   │ rubber │WearPlate│
 │ (half-  │ ~2.5 mm│  20–40 mm     │ anode|SE|cath. │   20–40 mm    │ ~2.5 mm│ (half-  │
 │  space) │        │               │  each < 1 mm   │               │        │  space) │
 └─────────┴────────┴───────────────┴────────────────┴───────────────┴────────┴─────────┘
   forward  ──────────────────────────────────────────────────────────────────▶
            ◀──────────────────────────────────────────────────────────────────  reverse
```

- **What the parts do**: the rods apply stack pressure and carry current to the cell, which sits in a PEEK casing. The PEEK is outside the 1D acoustic path as long as the beam stays within the rod and cell diameter.
- **Channels per record**: four, the transmission and the echo from each side (`voltage_transmission_forward`, `voltage_echo_forward`, `voltage_transmission_reverse`, `voltage_echo_reverse`).
- **Rubber couplant**: it's at both ends for symmetry. During cycling it's only needed at one end, and an asymmetric stack is supported.
- **Transducers A and B are the same model.**

## 1.2 Reference waveforms

A reference measurement records the pulse that enters the stack, through everything except the cell. The fitter deconvolves it (`ReferenceSource`) and predicts the cell measurement as

$$
y_{cell}(f) = \underbrace{\frac{y_{ref}(f)}{H_{ref}(f)}}_{\text{source } S(f)} \; H_{cell}(f)
$$

What cancels in this ratio and what doesn't:
- **Cancels**: the pulser, both transducers, the wear plates, the rubber and most of the beam spreading in the rods. Only the cell and its interfaces are left to fit.
- **Doesn't cancel**: differences between the reference and the cell measurement (settings, coupling, temperature, pressure). So the source is fixed by default. If needed, fit one gain or delay shared by all records (`fit_gain`, `fit_delay`), never a free pulse per record.

| ID | Configuration | Channel used | Gives | Notes |
|---|---|---|---|---|
| **R-T** | `WP \| rubber \| rod \| rod \| rubber \| WP`: rods face to face, no cell | transmission, both directions | $S \cdot T_A R_B$ through the full path | Main reference. Record both directions; they should agree by reciprocity. |
| **R-EA** | `WP \| rubber \| rod \| air`: pulse-echo off the free end of rod A | echo, side A | $S \cdot T_A R_A$ through side A | Rod end in air, $r \approx -1$. Use the first back-wall echo. |
| **R-EB** | same for rod B | echo, side B | $S \cdot T_B R_B$ | |
| R-C (optional) | `WP \| WP`: direct contact, thin couplant | transmission | transducer and wear-plate characterization | Used by the sweep fitter (`TMMFitter`) and the toy dataset. Not suitable as the cell reference with long rods (see below). |

**Why separate echo references.** The echo path uses one transducer as both sender and receiver ($T_A R_A$), while the transmission path uses one of each ($T_A R_B$). Since A and B are the same model, R-T is a reasonable stand-in for the echoes. Unit-to-unit differences remain, though, and R-EA/R-EB remove them for little extra effort.

**Why not direct contact for the cell.** The TMM assumes plane waves. A finite transducer beam spreads in the 20–40 mm rods (diffraction: its near field ends at about $D^2/4\lambda$). That spreading loss, and the frequency-dependent phase that comes with it, would be fitted as attenuation in the cell. A reference through the rods contains the same spreading, so it cancels.

**Settings that must match the cell measurements:**
- **Pulser and timing**: pulser voltage, `transducerFrequency`, `gainForward`/`gainReverse`, `dt`, `samples`, `measureDelay`, `measureTime`, and averaging.
- **`voltageRange`**: set it so the arrivals used for fitting aren't clipped. Saturated samples are masked, but they carry no information.
- **Pressure**: the same stack pressure, measured with the pressure logger. The rubber's thickness and coupling change with load, so **record the references at every pressure** used for the cell, or at least across that range, so the rubber can be given a pressure surrogate (§2.6).
- **Temperature**: the same, and logged. Steel's sound speed changes by roughly 0.01%/K, rubber's by much more.
- **Record length**: long enough for the second rod back-wall echo (≈ 4 × rod length / c ≈ 14–28 µs for 20–40 mm of steel).

**Repeatability.** Reseat and repeat each reference at least 5 times. The spread in amplitude and arrival time sets the prior width for any gain or delay fitted later, and the noise level for the automatic prior weight.

**Metadata to record** (put it in the SQLite parameters so `AcousticRecordDatabase(select=...)` can filter on it):
- configuration ID (R-T, R-EA, …)
- rod lengths, measured with a micrometer
- rubber thickness, unloaded and, if possible, loaded
- rod and transducer element diameters
- pressure, temperature and the transducer serial numbers

## 1.3 Layer-by-layer cell characterization

Build the cell up one layer at a time, so that each step adds one layer and one interface to a stack that's already fitted:

| Step | Stack between the rods | Fitted in this step | Frozen from earlier steps |
|---|---|---|---|
| 0 | none (references R-T, R-EA, R-EB) | source $S$, rubber pressure surrogate | |
| 1 | SE pellet | SE $c$, $\alpha$; rod\|SE contact stiffness $K(P)$ | step 0 |
| 2 | SE \| cathode composite | cathode $c$, $\alpha$; SE\|cathode interface | SE, rod\|SE |
| 3 | anode \| SE \| cathode (full cell) | anode (or Li) layer; anode\|SE interface | everything above |
| 4 | full cell during formation or cycling | changes: defects, interfaces, SEI, pressure response | step 3 as the "pristine" state |

For **every step**:
- **Pressure series**: increasing, then decreasing, at least 5 levels across the operating range. The hysteresis between them is itself informative about contact. This gives the $K(P)$ and rubber surrogates.
- **Repeats**: 3 or more at each pressure.
- **Ex-situ measurements of each layer**:
  - thickness after pressing (micrometer, or cross-section after the test)
  - diameter and mass, giving the density $\rho = m/(\pi r^2 d)$
- **Known densities and thicknesses are the most valuable inputs.** Thickness and sound speed are degenerate in time of flight (only $d/c$ is measured), so measure $d$ and fix it in the fit.

**Thin layers.** At 2.25 MHz the wavelength in the cell materials is about 1.5–3.6 mm. Layers thinner than about λ/10 (≈ 150–360 µm) only constrain the areal mass $\rho d$ and the stiffness $M/d$. Before measuring, run `wavelength_table(stack, f)`. If a layer you need to resolve comes out as a thin film:
- use a higher-frequency transducer pair (5–10 MHz) for the characterization steps, or
- build thicker test pellets of that material for step 1 or 2, or
- combine it with a neighbour (`combine_layers`) and accept an effective layer.

**Operando data (step 4).** Record the covariates the fitter can use: pressure, time, cell voltage, current, state of charge and temperature, each matched per waveform (`match_instrument`). They end up in `indexed_parameters` and then in `RecordData.covariates`.

**Validation samples.** If possible, measure one or two samples with a deliberate, known defect: a spacer with a hole (void or delamination), an unpressed or low-pressure contact (weak interface), or a pellet with a known porosity. They check that the defect surrogates find the right interface with the right strength.

---

# Part 2: Fitting process and objects

## 2.1 Process diagram

```
             EXPERIMENT (Part 1)                                          CODE
 ┌──────────────────────────────────────┐
 │ SQLite files: references, steps 1–4, │
 │ pressure series, operando            │
 └──────────────────┬───────────────────┘
                    │ AcousticRecordDatabase(select={...})        keep only matching rows
                    ▼
 h5: waveforms (W, N, T) + indexed_parameters (N,)                 pressure, time, swept values ...
                    │ RecordData.from_database(db, ...)            flatten, bandpass flag, covariates
                    ▼
 ┌──────────────────────────────┐    ┌───────────────────────────────────────────────────┐
 │ Reference records (R-T, R-E) │──▶ │ ReferenceSource.estimate: S(f) = y_ref / H_ref     │
 └──────────────────────────────┘    └───────────────────────┬───────────────────────────┘
                                                             │ source per channel
 Stack: Materials (nominal) ──▶ TransferMatrixModel ◀── elements: Spring / MassSpring / Gap
        wavelength_table, combine_layers            ◀── damage:   EffectiveMedium
                    │                                        │
                    ▼                                        ▼
 ┌───────────────────────────────────────────────────────────────────────────────────────┐
 │ RecordFitter(model, data, params={address: FitParam}, sources, surrogates, ...)        │
 │   1. mask: saturation, echo main bang, fit windows                                     │
 │   2. source init (gain / amplitude by least squares, t0 by cross-correlation)          │
 │   3. grid_search: defect parameters on a coarse grid (escapes the flat "no defect")    │
 │   4. fit(window=peel_window(i)): layer peeling, front to back, from both sides         │
 │   5. fit(): joint fit of all 4 channels, priors + sparsity + covariate surrogates       │
 └──────────────────────────────────────────┬────────────────────────────────────────────┘
                                            ▼
 RecordFitResult: table (value, std, bounds, near_bound), values per record, loss, history
        │ apply_to_model() → freeze → next step (Part 1 §1.3)
        ▼
 Viewers (tmm_viewers): waveforms through each layer, TMM peaks vs theoretical time of flight
```

## 2.2 Objects

```
tmm_config.py
├── Material(name, density, sound_speed | modulus, thickness, alpha0, alpha_power, f_ref)
│     .modulus .Z .wavelength(f) .replace(...)        MATERIALS: library (Steel_top, Buna-N 50A, LPSCl, NMC, Li, Air, ...)
├── FitParam(value, lower, upper, fit, prior_sigma, transform='tanh'|'log'|'none', per_record, sparsity, step)
├── SignalConfig(dt, n_samples, t_start, f0, sigma, t0, amplitude, pad_after)       time grid and default pulse
├── AcquisitionConfig(voltage_range, lower_fs_coeff, upper_fs_coeff, filter_order)  clip level, bandpass
└── helpers: stack_from_names, default_fit_params, wavelength_table, combine_layers, longitudinal_modulus

tmm_elements.py                                     defects, inserted between or inside layers
├── SpringInterface(compliance C = 1/K, loss_factor)        contact loss, kissing bond, weak interface
├── MassSpringInterface(compliance, areal_mass, loss)       SEI / interphase
├── GapInterface(thickness, fill='Air')                     delamination, void
└── EffectiveMedium(porosity, scatter_alpha, exponent, fill) cracks / pores inside a layer

tmm.py
└── TransferMatrixModel(layers, signal, acquisition, device, dtype, dispersion, interfaces, damage)
      stack edits      set_layers, update_layer, insert_layer, remove_layer, set_interface, set_damage, substack
      physics          transfer_matrix, layer_transfer_matrices, responses(reverse=) → (H_t, H_r), energy_check
      signals          morlet_pulse, apply_response, propagate_waveform, reflect_waveform, simulate
      preprocessing    bandpass_filter, voltage_cutoff, saturation_mask
      paths            generate_acoustic_paths, theoretical_path_time(s), find_peak_inds, compare_peak_times
      plots            plot_layers, plot_waveforms, plot_response, plot_results, plot_acoustic_path, plot_peaks

tmm_records.py                                     fitting of records (N, C, T)
├── RecordData(y, raw, time, channels, covariates, parameters, bandpassed, acquisition)
│     .from_arrays(...)  .from_database(db, records, group, dataset, covariates)  .select(...)
├── MorletSource(f_c, sigma, t0, amplitude, phase, fit=..., per_record)          when no reference exists
├── ReferenceSource(waveform, time, stack, kind, reverse, fit_gain, fit_delay)   deconvolved reference
├── CovariateSurrogate(covariate, kind='power'|'linear', x_ref, coefficient)     v(x) = v_ref (x/x_ref)^m
├── default_params(model, layers, keys, prior_sigma) → {address: FitParam}
├── RecordFitter(model, data, params, sources, tie, surrogates, channel_weights, fit_window, echo_start, prior_weight, ...)
│     grid_search, fit, predict, loss_terms, apply_to_model, interface_times, peel_window
│     plot_history, plot_fits, plot_params, plot_reference
└── RecordFitResult(table, values, loss, history)   .save / .load (JSON)

tmm_fitter.py                                      transducer frequency sweep (Part 1 R-C, toy dataset)
└── SweepData, TMMFitter (stages A per-frequency → B surrogate → C joint), FitResult, main_bang_end

data/acoustic_datasets.py
└── AcousticRecordDatabase(select=..., rtol, atol)  AcousticDatabase child; select_rows hook keeps matching rows only

viz/tmm_viewers.py                                 panel/holoviews, served on the web
└── TMMViewer: Layers tab (wave through each layer) and Paths tab (TMM peaks vs time of flight)
```

**Addresses.** Every fittable quantity has a string address. Anything without a `FitParam`, or with `fit=False`, stays at the model's value. So fitting one property while keeping everything else fixed is just a one-entry `params` dict.

| Address | Quantity |
|---|---|
| `layer3.sound_speed` | a `Material` field: `sound_speed`, `density`, `thickness`, `alpha0`, `alpha_power` |
| `interface3.compliance` | a parameter of the element at interface 3 (between layers 2 and 3) |
| `damage4.porosity` | a parameter of the damage model of layer 4 |
| `half_space.forward.phase` | input half-space phase (or `.delay`) |
| `source.<channel>.gain` | reference gain or delay; Morlet amplitude, `f_c`, `sigma`, `t0`, `phase` |
| `surrogate.interface3.compliance.coefficient` | covariate exponent or slope |

`tie={'layer5.sound_speed': 'layer2.sound_speed'}` (or `{5: 2}` for all properties of a layer) shares values between addresses, e.g. the two identical rods. Reverse channels use the mirrored stack automatically.

## 2.3 What a layer is in the model

Each element contributes matrices to the product in [summary.md](summary.md), $T = \Phi\, D_{01} P_1 D_{12} P_2 \cdots D_{n-1,n}$:

| Element | Matrix | Parameters |
|---|---|---|
| Layer | propagation $P = \mathrm{diag}(e^{(ik+\alpha)d}, e^{-(ik+\alpha)d})$ | $c$, $\rho$, $d$, $\alpha_0$, $n$ |
| Perfect bond (default) | $D = \frac{1}{t}\begin{bmatrix}1 & r\\ r & 1\end{bmatrix}$ from $Z_n$, $Z_m$ | none |
| Spring interface | $G = W_m^{-1} S W_n$ with state matrix $S = \begin{bmatrix}1 & 0\\ i\omega C & 1\end{bmatrix}$ in (pressure, velocity); $C = 0$ gives $D$ | $C = 1/K$, loss factor $\eta$ |
| Mass–spring | $S = M(m/2)\, S_C\, M(m/2)$ | $C$, areal mass $m$ |
| Gap | exact thin layer of the fill medium | thickness, fill |
| Effective medium | modifies the layer: $\rho' = (1-\phi)\rho + \phi\rho_f$, $M' = M(1-\phi)^p$, $\alpha' = \alpha + \alpha_s$ | porosity $\phi$, scattering $\alpha_s$ |
| Input half-space | $\Phi = \mathrm{diag}(e^{i\theta}, e^{-i\theta})$, $\theta = \phi_0 + 2\pi f\tau_0$ | $\phi_0$, $\tau_0$ |

**SSB degradation modes and their surrogates:**

| Mode | Surrogate |
|---|---|
| Interfacial void, contact loss | `SpringInterface`: $K$ falls; $K(P)$ via `CovariateSurrogate` |
| Delamination | `GapInterface` |
| Cracks or voids inside an electrode | `EffectiveMedium`: $c$ and $\rho$ down, $\alpha$ up |
| Dendrite | `EffectiveMedium` change of the SE, or a stiffened interface |
| Unstable SEI | `MassSpringInterface` growing over time, or a thin layer |

## 2.4 What the data can resolve: layer and feature regimes

`wavelength_table(stack, f, feature_sizes)` prints both regimes for each layer.

**Layer regime** (thickness $d$ vs wavelength $\lambda = c/f$) decides which properties the data can determine:

| Regime | Condition | Data constrains | Modelling |
|---|---|---|---|
| half-space | $d = 0$ | only $Z$ | fix $c$ |
| resolved | $d \ge$ cycles · λ/2 | front and back echoes separate: $c$, $\rho$, $\alpha$ | fit alone, time-gated |
| interference | λ/10 ≤ $d$ < cycles · λ/2 | echoes overlap; resolved through spectral resonances | fit with neighbours |
| thin film | $d$ < λ/10 | only $\rho d$ and $M/d$ | combine, or tight priors |

**Feature regime** ($ka = 2\pi a/\lambda$ for a particle, pore, crack or grain size $a$) decides how microstructure enters:

| Regime | Condition | Effect | Modelling |
|---|---|---|---|
| effective medium | $ka$ < 0.3 | shifts average $\rho$, $c$, $\alpha$ | change layer properties / `EffectiveMedium` |
| stochastic | 0.3 ≤ $ka$ < 3 | strong frequency-dependent scattering | larger $\alpha_0$, $n$ |
| geometric | $ka$ ≥ 3 | features reflect like interfaces | explicit element (gap, spring) |

**What these regimes mean for the impedance $Z = \rho c$:**
- **Effective medium:** $Z$ changes too, which changes the interface matrices on both sides of the layer.
- **Strong attenuation:** $Z$ becomes complex, $\tilde Z = \rho\omega/\tilde k$. The code uses the real $\rho c$, which is off by about $\alpha c/2\pi f$: below 1% for the solids here, several percent for lossy rubber.
- **Geometric features:** these get their own element.

**For this stack at 2.25 MHz:**
- **Resolved:** the rods and the rubber.
- **Thin films or interference layers:** the sub-millimetre cell layers. Combining them with `combine_layers` keeps the total thickness, the areal mass and the series (Reuss) stiffness.

## 2.5 Parameters: priors, bounds and sparsity

- **Nominal values and priors.** Each parameter starts at its nominal value $\theta_0$. A Gaussian prior adds $\text{prior\_weight}\sum((\theta-\theta_0)/\sigma)^2$, which makes the result a MAP estimate.
  - A *tight* prior (small $\sigma$) is a soft preference, not a constraint.
  - `prior_weight='auto'` sets it to noise²/$n_{eff}$, so σ is in the parameter's own units.
  - Set σ with `default_params(..., prior_sigma={'sound_speed': 0.05})`, i.e. 5% of nominal.
- **Bounds** are enforced by reparametrization. The optimizer moves an unbounded $u$:
  - `transform='tanh'`: $v = \text{lo} + (\text{hi}-\text{lo})\,\tfrac12(\tanh u + 1)$, which equals sigmoid(2u). Use it for bounded physical properties. It is smooth and always inside the bounds, but its gradient vanishes at the bounds, so a result flagged `near_bound` is a warning sign.
  - `transform='log'`: the same map on $\log v$. Use it for scale parameters spanning decades (compliance, gap thickness, $\alpha_0$), where steps should be relative.
  - `transform='none'`: unbounded.
- **Sparsity.** Defect parameters have `sparsity > 0`, a linear (L1) penalty on their normalized distance from "no defect". A defect is only switched on when the data needs it.
- **Per-record parameters.** With `per_record=True`, each record gets its own value. Use it for things that change between records but have no covariate model.

## 2.6 Covariate surrogates (pressure)

Contact stiffness, rubber coupling and possibly attenuation depend on stack pressure. Fitting them per record, unconstrained, wastes information. Instead, a `CovariateSurrogate` writes the parameter as a function of a covariate and fits its coefficient across all records:

$$
K(P) = K_{ref}\left(\frac{P}{P_{ref}}\right)^{m} \quad (\texttt{kind='power'}),\qquad v(x) = v_{ref}\left(1 + b\,\frac{x - x_{ref}}{x_{ref}}\right) \quad (\texttt{kind='linear'})
$$

The power law follows from rough-surface contact mechanics. Pressure comes from `indexed_parameters['pressure']`, matched in time by `match_instrument`, and `RecordData.from_database` picks it up as a covariate.

## 2.7 Forward model and loss

$$
\hat y_{n,c}(t) = \mathcal{F}^{-1}\Big[ X_c(f)\; H_c(f;\theta_n)\; |H_{bp}(f)|^2 \Big]
$$

- **Source $X_c$**: a reference spectrum (`ReferenceSource`), or a Morlet pulse when there is no reference.
- **Stack response $H_c$**: $1/T_{00}$ for transmission, $T_{10}/T_{00}$ for echo. Defect elements and the half-space phase are included.
- **Bandpass $|H_{bp}|^2$**: the zero-phase equivalent of `sosfiltfilt`, applied only if the data were bandpassed.
- **Where the response is evaluated**: in the frequency domain, at every FFT bin. The loss is computed in the time domain:

$$
\mathcal{L} = \underset{n}{\mathrm{mean}}\sum_c w_c\frac{\lVert m \odot (\hat y - y)\rVert^2}{\lVert m \odot y\rVert^2} + \text{prior\_weight}\sum\Big(\frac{\theta-\theta_0}{\sigma}\Big)^2 + \sum \text{sparsity}\cdot s(\theta) \;\big[+\ \text{spectral\_weight}\cdot\text{log-spectrum misfit}\big]
$$

- **Normalized misfit**: 1 means no better than predicting zero. The noise floor at 1% noise is about 0.01–0.05, depending on how much of the record is signal.
- **Mask $m$**: removes saturated samples (plus a guard band), the echo main bang (the end of its fast electrical edges, `main_bang_end`) and anything outside the fit windows.
- **Why a time-domain loss**: the masks and gates only exist in time. Parseval's theorem makes unmasked time- and frequency-domain squared errors equal, so the two are not added together. The optional log-spectral term carries different information (it is phase-insensitive and attenuation-sensitive).

## 2.8 Fitting procedure

```python
from ultrasonic_ml.models.tmm_config import stack_from_names, SignalConfig, AcquisitionConfig, FitParam
from ultrasonic_ml.models.tmm import TransferMatrixModel
from ultrasonic_ml.models.tmm_elements import SpringInterface
from ultrasonic_ml.models.tmm_records import RecordData, RecordFitter, ReferenceSource, CovariateSurrogate, default_params

data  = RecordData.from_database(db)                         # (N, 4, T) + covariates (pressure, ...)
model = TransferMatrixModel(stack, SignalConfig(dt=data.dt, n_samples=data.n, f0=2.25e6), data.acquisition,
                            interfaces={3: SpringInterface(), 5: SpringInterface()},    # candidate defects
                            device="cuda", dtype="float32")
sources = {"voltage_transmission_forward": ReferenceSource(y_rt, t, ref_t_stack, "transmission"),
           "voltage_transmission_reverse": ReferenceSource(y_rt, t, ref_t_stack, "transmission", reverse=True),
           "voltage_echo_forward":         ReferenceSource(y_ea, t, ref_ea_stack, "echo"),
           "voltage_echo_reverse":         ReferenceSource(y_eb, t, ref_eb_stack, "echo")}
params = default_params(model, layers=[3], keys=["sound_speed", "alpha0"], prior_sigma={"sound_speed": 0.05})
fitter = RecordFitter(model, data, params=params, sources=sources,
                      surrogates={"interface3.compliance": CovariateSurrogate("pressure")})
fitter.fit(300, window=fitter.peel_window(3, "forward"))     # peel: echoes up to interface 3 only
res = fitter.fit(500, lbfgs_steps=20)                        # joint: all channels
res.table; fitter.plot_fits(); fitter.plot_params(covariate="pressure")
fitter.apply_to_model()                                      # freeze, then the next step of Part 1 §1.3
```

1. **Sources.** `ReferenceSource.estimate` solves a masked least-squares deconvolution (Wiener start, then L-BFGS), restricted to the filter band when the data are bandpassed. Its misfit should be close to the noise level; check it with `plot_reference`.
2. **Initialization.** Source gains and amplitudes are solved by linear least squares, and arrival times by cross-correlation.
3. **Grid search** (automatic on the first `fit` for defect parameters). Near "no defect" the waveform barely depends on a defect's strength: a weak spring's first-order effect is only a phase shift. Gradient descent plus sparsity would therefore stay at the lower bound. Each defect parameter is tried on a 13-point (log) grid, plus its current value, and the best is kept.
4. **Layer peeling.** `peel_window(i, side)` limits the fit to the echo channel of one side, up to the echo of interface `i` plus about a pulse length. `interface_times(side)` lists the expected echo delay of each interface. Fit front to back from both sides, then freeze.
5. **Joint fit.** All channels with priors, sparsity and surrogates. Adam with learning rates set from physical step sizes (0.3% of $c$ per step, 2% relative for log parameters, …) and a cosine schedule, then optional L-BFGS.
6. **Diagnostics:**
   - `plot_fits`: residuals per channel
   - `res.table['near_bound']`
   - `plot_params(covariate=...)`: the parameter against pressure
   - the loss at the fit vs at nominal values
   - when parameters trade off (thin layers): fix one, or use priors

## 2.9 CPU and GPU

Everything is PyTorch, on `device='cpu'` (float64) or `'cuda'` (float32; consumer RTX GPUs run float64 at about 1/64 speed). Records are fitted as one batch.

| Synthetic SSB stack, 4 × 25 000 samples, single-property fit (300 Adam + 20 L-BFGS) | Time |
|---|---|
| RTX 5070 Ti, float32 | 3.6 s |
| CPU, float64 | 18 s |

## 2.10 Validation (synthetic)

Setup:
- Stack: `WP | rubber 2.5 mm | rod 20 mm | LPSCl 0.6 mm | NMC 0.3 mm | rod | rubber | WP`
- Signal: 2.25 MHz, 1% noise per channel
- Sources: references R-T and R-E, simulated

Results:

| Test | Result |
|---|---|
| Reference deconvolution | misfit 1e-3 (transmission), < 1e-6 (echo) |
| SE sound speed only, started 5% off | 0.53% error; the loss at the fit is below the loss at the true value, so the error is the noise limit for a 0.6 mm interference-regime layer |
| Defect localization: spring $C = 3\times10^{-13}$ m/Pa at rod\|SE, candidates at rod\|SE and SE\|NMC | $3.2\times10^{-13}$ at rod\|SE; the other candidate stays at "no defect" |
| Pressure surrogate, 6 records, $C \propto P^{-0.7}$ | exponent −0.710; per-record $C$ within 6–8% |
| CPU vs GPU | same parameters to 3 digits |
| Element checks | zero-strength elements equal a perfect bond (1e-16); gap equals an inserted air layer (1e-14); lossless elements conserve energy; reciprocity holds |

## 2.11 Transducer frequency sweep (`TMMFitter`)

`TMMFitter` (in `tmm_fitter.py`) characterizes the transducers and wear plates from a `transducerFrequency` sweep in direct contact (reference R-C). That is the toy dataset, `transducer_transducer_sweep_frequency.sqlite3`, worked through in [frequency_sweep_fit.ipynb](frequency_sweep_fit.ipynb).
- **Source**: a free Morlet pulse per sweep point, initialized by matched filtering, with a smoothness penalty across the sweep.
- **Stage A** fits $c$, $\rho$ and $\alpha$ independently at each sweep point.
- **Stage B** summarizes them into a power-law and Kramers–Kronig surrogate: $\alpha(f) = \alpha_0(f/f_{ref})^n$, with $c(f)$ from causality.
- **Stage C** fits the surrogate jointly across all sweep points.
- **Options**: `fit_source` (True, False or a subset of the Morlet keys) and `fit_echo_gain` freeze the source when it's known.
- **Toy result**: wear plate $c \approx$ 2600–2750 m/s, $Z \approx$ 6.4–7 MRayl, $\alpha \approx$ 90 Np/m at 2.29 MHz.
- **Limits**: the received spectrum peaks near 2.25 MHz for every setting ≥ 1.4 MHz, so the sweep barely changes the probing frequency. The echo is mostly electrical in that dataset.

## 2.12 Planned

- **Physics-decoder variational autoencoder (VAE)** for $10^5$–$10^6$ records:
  - An encoder maps a waveform plus its covariates to a distribution over the TMM and defect parameters.
  - The decoder is the fixed TMM.
  - The KL term is the prior of §2.5.
  - It is trained on TMM simulations (`simulate` with batched properties) and refined per record with a few Levenberg–Marquardt steps.
- **Levenberg–Marquardt** for fits with few parameters per record.
- **Complex impedance** for strongly attenuating layers.
- **Mother waveform** stored as a group attribute (deferred until the fitting is settled).

---

# Part 3: Glossary of terms and field practices

*For my own records. The references are starting points to check; none has been verified line by line.*

### Acoustics and the TMM

| Term | Meaning here | Look up |
|---|---|---|
| Transfer matrix method (TMM) | Product of 2×2 interface and propagation matrices relating wave amplitudes across a layered stack | Brekhovskikh, *Waves in Layered Media* (1980); Byrnes, arXiv:1603.02720 (2016) |
| Propagation matrix $P$ | Phase and attenuation across one layer | [summary.md](summary.md) |
| Interface matrix $D$ | Continuity of pressure and particle velocity at a perfect bond | Kinsler et al., *Fundamentals of Acoustics* (2000) |
| Acoustic impedance $Z=\rho c$; complex impedance | Pressure/particle-velocity ratio; $\rho\omega/\tilde k$ in a lossy medium | Kinsler et al. (2000); Szabo, *Diagnostic Ultrasound Imaging* (2004) |
| $r$, $t$ (pressure, normal incidence) | $r=(Z_2-Z_1)/(Z_1+Z_2)$, $t=2Z_2/(Z_1+Z_2)$ | Kinsler et al. (2000) |
| Z-weighted energy conservation | $\lvert R\rvert^2 + (Z_{in}/Z_{out})\lvert T\rvert^2 = 1$ for a lossless stack | Kinsler et al. (2000) |
| Half-space, reference plane | Semi-infinite medium; its unknown reference plane appears as a phase | [summary.md](summary.md) |
| Reciprocity | Swapping source and receiver gives the same transfer function (up to impedance factors) | Achenbach, *Reciprocity in Elastodynamics* (2003) |
| Longitudinal modulus $M$ | $\rho c_L^2 = K + \tfrac43 G$; the modulus for plane waves in a laterally constrained layer (not Young's $E$) | Rose, *Ultrasonic Waves in Solid Media* (1999); Mavko et al., *Rock Physics Handbook* (2009) |
| Diffraction, beam spreading, near field | Finite transducers emit a beam; near-field length ≈ $D^2/4\lambda$; beyond it amplitude falls and phase shifts with frequency | Krautkrämer & Krautkrämer, *Ultrasonic Testing of Materials* (1990); Schmerr, *Fundamentals of Ultrasonic NDE* (2016) |
| Diffraction correction | Frequency-dependent correction for beam spreading (Seki / Lommel integral) | Seki et al., *J. Acoust. Soc. Am.* 28, 230 (1956); Rogers & Van Buren, *JASA* 55, 724 (1974) |
| Grain scattering | Scattering from polycrystalline grains; Rayleigh regime ($\alpha\propto f^4$) when grains ≪ λ | Papadakis (1965/1968); Stanke & Kino, *JASA* 75, 665 (1984) |
| Mode conversion, side-wall echoes | Longitudinal → shear conversion at rod walls gives trailing arrivals in narrow rods | Redwood, *Mechanical Waveguides* (1960) |

### Thin layers, effective media and interfaces

| Term | Meaning here | Look up |
|---|---|---|
| Thin-film (long-wavelength) limit | $d \ll \lambda$: a layer acts as a mass $\rho d$ plus a spring $M/d$ | Rokhlin & Wang, *JASA* 89, 503 (1991) |
| Reuss (series) average | $D/M = \sum d_i/M_i$ for layers in series | Reuss (1929); Mavko et al. (2009) |
| Effective medium theory | Average properties of a material with sub-wavelength inclusions, pores or cracks | Kuster & Toksöz, *Geophysics* 39, 587 (1974); Mavko et al. (2009) |
| Scattering regimes by $ka$ | Rayleigh ($ka\ll1$), stochastic ($ka\sim1$), geometric ($ka\gg1$); thresholds 0.3 and 3 are conventions | Papadakis (1968); Stanke & Kino (1984) |
| Interfacial contact stiffness $K$ | Stress per unit displacement jump across an imperfect interface (Pa/m) | Kendall & Tabor, *Proc. R. Soc. A* 323, 321 (1971) |
| Spring (quasi-static) interface model | Stress continuous, displacement jump = stress/$K$; frequency-dependent $r$, $t$ | Baik & Thompson, *J. Nondestr. Eval.* 4, 177 (1984) |
| Pressure dependence of $K$ | $K$ grows with load roughly as a power law (more asperities in contact) | Drinkwater, Dwyer-Joyce & Cawley, *Proc. R. Soc. A* 452, 2613 (1996); Greenwood & Williamson (1966) |
| Kissing bond | Interface in contact but weakly bonded; acoustically a finite $K$ | Nagy, *J. Adhesion Sci. Technol.* 5, 619 (1991) |
| Interphase / mass–spring model | Thin interlayer as areal mass plus spring | Rokhlin & Wang (1991) |

### Attenuation and dispersion

| Term | Meaning here | Look up |
|---|---|---|
| Neper, decibel | Amplitude $e^{-\alpha d}$; 1 Np = 8.686 dB | any acoustics text |
| Power-law attenuation | $\alpha(f)=\alpha_0(f/f_{ref})^n$ | Szabo, *JASA* 96, 491 (1994) |
| Kramers–Kronig relations | Causality links attenuation and dispersion; gives $c(f)$ from $\alpha_0$, $n$ | Szabo (1994); O'Donnell, Jaynes & Miller, *JASA* 69, 696 (1981) |

### Signal processing

| Term | Meaning here | Look up |
|---|---|---|
| FFT convention | NumPy $X(f)=\sum x_n e^{-i2\pi f t_n}$; a delay τ multiplies by $e^{-i2\pi f\tau}$ | NumPy documentation |
| Parseval's theorem | Energy is equal in time and frequency domains | Oppenheim & Schafer, *Discrete-Time Signal Processing* (2010) |
| Deconvolution, Wiener filter | $S = Y H^*/(\lvert H\rvert^2 + \epsilon)$; regularized inverse filtering | Oppenheim & Schafer (2010) |
| Butterworth, zero-phase filtering | Maximally flat IIR; forward–backward (`sosfiltfilt`) gives $\lvert H\rvert^2$ and zero phase | Gustafsson, *IEEE Trans. Signal Process.* 44, 988 (1996) |
| Hilbert envelope | Magnitude of the analytic signal | Oppenheim & Schafer (2010) |
| Morlet / Gabor pulse | Gaussian-windowed cosine source model | Gabor (1946); Goupillaud, Grossmann & Morlet (1984) |
| Matched filter, cross-correlation | Correlation with a template maximizes SNR; used for arrival times | Turin, *IRE Trans. Inf. Theory* 6, 311 (1960) |
| Cycle skipping | Local minima one period apart in phase-sensitive misfits | Virieux & Operto, *Geophysics* 74, WCC1 (2009) |

### Estimation and optimization

| Term | Meaning here | Look up |
|---|---|---|
| Inverse problem, identifiability | Different parameter values must give different data to be recoverable | Tarantola, *Inverse Problem Theory* (2005) |
| Gaussian prior, MAP, Tikhonov | Quadratic penalty = Gaussian prior; minimum = MAP estimate | Tarantola (2005); Tikhonov & Arsenin (1977) |
| L1 sparsity penalty | Drives unneeded parameters to zero (here: defects off unless needed) | Tibshirani, *J. R. Stat. Soc. B* 58, 267 (1996) |
| Bounded reparametrization | tanh/sigmoid to $[a,b]$, exp/softplus to $(0,\infty)$ | Nocedal & Wright, *Numerical Optimization* (2006) |
| Grid search / multistart | Coarse search to find the right basin before local optimization | Nocedal & Wright (2006) |
| Adam, L-BFGS, Levenberg–Marquardt | Adaptive first-order; quasi-Newton; damped Gauss–Newton | Kingma & Ba (2015); Liu & Nocedal (1989); Marquardt (1963) |
| VAE, amortized inference | Encoder–decoder trained with reconstruction + KL; a network that outputs posteriors for any input | Kingma & Welling (2014); Cranmer, Brehmer & Louppe, *PNAS* 117, 30055 (2020) |

### Field practices to look up

| Practice | Why it matters here | Look up |
|---|---|---|
| Reference / calibration measurements before each session | Defines the source; cancels transducer and coupling | ASTM E1065 (transducer characterization); ASTM E317 (instrument evaluation) |
| Buffer-rod (delay-line) technique | Rods separate cell echoes from the main bang; back-wall echo ratios give $Z$ and $\alpha$ | Papadakis, *JASA* 42, 1045 (1967) (buffer-rod attenuation); Sachse & Pao, *J. Appl. Phys.* 49, 4320 (1978) |
| Sound speed by pulse-echo time of flight | Standard method and its error sources | ASTM E494 (measuring ultrasonic velocity) |
| Attenuation measurement and diffraction correction | Separating material loss from beam spreading | ASTM E664 (apparent attenuation); Papadakis (1966, 1967) |
| Couplant reproducibility | Coupling layer thickness and pressure change amplitude and phase | Krautkrämer & Krautkrämer (1990) |
| Contact acoustics vs pressure | Measuring $K(P)$ from reflection coefficient vs load | Drinkwater et al. (1996); Dwyer-Joyce, *Proc. IMechE J* 219, 347 (2005) |
| Ultrasonic monitoring of batteries | Time-of-flight / amplitude vs state of charge, gas, delamination | Hsieh et al., *Energy Environ. Sci.* 8, 1569 (2015); Deng et al., *Adv. Energy Mater.* 10, 2000806 (2020) |
| Acoustic studies of SSB interfaces and pressure | Stack pressure, void formation at Li \| SE, contact loss | literature search: "ultrasonic solid-state battery stack pressure", "acoustic void Li metal anode" |
| Temperature compensation | Sound speed drifts with temperature | Krautkrämer & Krautkrämer (1990) |
| Signal averaging and SNR | Averaging N pulses improves SNR by √N; sets the noise level used for priors | Schmerr (2016) |
