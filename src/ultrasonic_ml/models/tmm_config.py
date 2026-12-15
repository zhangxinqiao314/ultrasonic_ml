"""
Configuration for the transfer matrix model (TMM) and its fitter.

All values are stored in SI units (s, m, Hz, kg/m^3, m/s, Np/m). Waveform
voltages follow the acquisition software and are stored in mV.

Mapping to the acquisition parameters
-------------------------------------
The acquisition parameters are collected in
``ultrasonic_ml.data.acoustic_datasets.AcousticDatabase.get_sqlite_parameters``
(read from the ``parameters`` table of the experiment's SQLite file by
``ultrasonic_ml.data.sqlite_datasets.AcousticSQlite``). The fields below are
read from those parameters by ``SignalConfig.from_sqlite_parameters`` and
``AcquisitionConfig.from_sqlite_parameters``.

======================  ==========  =============================  ====================
acquisition parameter   unit        field here                     default here
======================  ==========  =============================  ====================
``dt``                  s           ``SignalConfig.dt``            2e-9
``f_s``                 Hz          ``1 / SignalConfig.dt``        5e8
``samples``             --          ``SignalConfig.n_samples``     10000
``measureDelay``        us          ``SignalConfig.t_start``       0.0
``measureTime``         us          record length (informational)  n_samples * dt
``transducerFrequency`` MHz         ``SignalConfig.f0`` (Hz)       2.25e6
``voltageRange``        V (total)   ``AcquisitionConfig            2.0  (= +-1000 mV)
                                    .voltage_range``
``gainForward``,        --          not applied (ungain is a TODO  --
``gainReverse``,                    in ``AcousticDatabase
``voltageOffset*``                  .setup_preprocessed_data``)
======================  ==========  =============================  ====================

The bandpass defaults ``lower_fs_coeff = 1/250``, ``upper_fs_coeff = 1/5`` and
``filter_order = 3`` are the same as ``AcousticDatabase.setup_preprocessed_data``
/ ``AcousticDatabase._build_filter_sos`` and
``AcousticDatabase._setup_mother_waveform``, i.e. a 3rd order Butterworth
bandpass from 2 MHz to 100 MHz at f_s = 500 MHz applied with ``sosfiltfilt``.

Note on the elastic modulus
---------------------------
``Material.from_modulus`` uses c = sqrt(M / rho). For bulk longitudinal waves,
M is the P-wave (longitudinal) modulus M = E (1 - nu) / ((1 + nu)(1 - 2 nu)),
not Young's modulus E (E is only correct for thin rods, and K = rho c^2 only
for fluids). The library below keeps the moduli used in ``tmm_np.py`` so the
two implementations give identical results. Use ``longitudinal_modulus`` to
convert from (E, nu) when better values are available.
"""

import re
import ast
from dataclasses import dataclass, field, asdict, replace

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def format_chem_formula(formula, mode="mpl"):
    """
    Convert 'Li_0.9 Ni_0.6 Mn_0.2 Co_0.2 O_2' style strings into
    properly subscripted chemical formulas. Copied from ``tmm_np.py``.

    Parameters
    ----------
    formula : str
        Formula with ``_`` before each subscript.
    mode : str, optional
        ``'mpl'`` for matplotlib mathtext, ``'unicode'`` for unicode subscripts,
        ``'html'`` for ``<sub>`` tags. Default is ``'mpl'``.

    Returns
    -------
    str
        Formatted formula.
    """
    tokens = re.findall(r'([A-Za-z]+)_?([\d.]*)', formula.replace(" ", ""))
    tokens = [(el, num) for el, num in tokens if el]

    if mode == "mpl":
        parts = [f"{el}_{{{num}}}" if num else el for el, num in tokens]
        return r"$\mathrm{" + "".join(parts) + "}$"
    elif mode == "unicode":
        sub_map = str.maketrans("0123456789.", "₀₁₂₃₄₅₆₇₈₉.")
        return "".join(f"{el}{num.translate(sub_map)}" if num else el for el, num in tokens)
    elif mode == "html":
        return "".join(f"{el}<sub>{num}</sub>" if num else el for el, num in tokens)
    raise ValueError("mode must be 'mpl', 'unicode', or 'html'")


def longitudinal_modulus(E, nu):
    """
    P-wave (longitudinal) modulus from Young's modulus and Poisson's ratio.

    Parameters
    ----------
    E : float
        Young's modulus in Pa.
    nu : float
        Poisson's ratio.

    Returns
    -------
    float
        Longitudinal modulus M in Pa, with c_L = sqrt(M / rho).
    """
    return E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))


def _param_value(parameters, key, default=None):
    """
    Read a value from either parameter dictionary format.

    ``AcousticSQlite.parameters`` stores plain values, while
    ``AcousticDatabase.parameters`` stores ``{'value': ..., 'unit': ...}``.

    Parameters
    ----------
    parameters : dict
        Parameter dictionary.
    key : str
        Parameter name.
    default : Any, optional
        Value returned when the key is missing or None.

    Returns
    -------
    Any
        The parameter value.
    """
    value = parameters.get(key, default)
    if isinstance(value, dict): value = value.get('value', default)
    return default if value is None else value


# -----------------------------------------------------------------------------
# Materials
# -----------------------------------------------------------------------------

@dataclass
class Material:
    """
    Acoustic properties of one layer.

    Attenuation follows a power law alpha(f) = alpha0 * (|f| / f_ref) ** alpha_power.
    With ``alpha_power = 0`` the attenuation is frequency independent, which is
    the behavior of ``tmm_np.py``.

    Parameters
    ----------
    name : str
        Material name, used as the key in ``MATERIALS``.
    density : float
        Density in kg/m^3.
    sound_speed : float
        Longitudinal phase velocity at ``f_ref`` in m/s.
    thickness : float
        Layer thickness in m. Use 0 for a half-space (only its impedance enters).
    alpha0 : float, optional
        Attenuation at ``f_ref`` in Np/m. Positive values attenuate. Default 0.
    alpha_power : float, optional
        Power-law exponent of the attenuation. Default 1 (linear in f).
    f_ref : float, optional
        Reference frequency in Hz for ``alpha0`` and ``sound_speed``. Default 1 MHz.
    name_mpl : str, optional
        Label for matplotlib. Defaults to ``name``.
    """
    name: str
    density: float
    sound_speed: float
    thickness: float
    alpha0: float = 0.0
    alpha_power: float = 1.0
    f_ref: float = 1e6
    name_mpl: str | None = None

    def __post_init__(self):
        if self.name_mpl is None: self.name_mpl = self.name

    @classmethod
    def from_modulus(cls, name, density, modulus, thickness, **kwargs):
        """
        Build a material from a modulus with c = sqrt(modulus / density).

        Parameters
        ----------
        name : str
            Material name.
        density : float
            Density in kg/m^3.
        modulus : float
            Longitudinal modulus in Pa (see module docstring).
        thickness : float
            Layer thickness in m.
        **kwargs
            Other ``Material`` fields.

        Returns
        -------
        Material
        """
        return cls(name=name, density=float(density), sound_speed=float(np.sqrt(modulus / density)),
                   thickness=float(thickness), **kwargs)

    @property
    def Z(self):
        """Acoustic impedance rho * c in Rayl (kg/m^2/s)."""
        return self.density * self.sound_speed

    @property
    def modulus(self):
        """Modulus rho * c^2 in Pa."""
        return self.density * self.sound_speed ** 2

    def wavelength(self, f):
        """Wavelength c / f in m at frequency ``f`` (Hz)."""
        return self.sound_speed / f

    def replace(self, **changes):
        """Return a copy with the given fields changed."""
        return replace(self, **changes)

    def to_dict(self):
        """Return the fields and derived properties as a dictionary."""
        d = asdict(self)
        d.update(Z=self.Z, modulus=self.modulus)
        return d


def _materials_from_table(names, density, modulus, thickness, attenuation=None, mpl=True):
    """Build ``Material`` objects from the column format used in ``tmm_np.py``."""
    attenuation = np.zeros(len(names)) if attenuation is None else attenuation
    return {n: Material.from_modulus(n, rho, E, d, alpha0=float(a), alpha_power=0.0,
                                     name_mpl=format_chem_formula(n, "mpl") if mpl else n)
            for n, rho, E, d, a in zip(names, density, modulus, thickness, attenuation)}


# Values copied from tmm_np.py (attenuation is frequency independent there, so alpha_power = 0).
MATERIALS: dict[str, Material] = {}
MATERIALS.update(_materials_from_table(
    ["Si", "Li Si", "Li_12 Si_7", "Li_13 Si_4", "Li_15 Si_4", "Li_22 Si_5 / Li_4.4 Si"],
    np.array([2.3, 1.93, 1.55, 1.28, 1.22, 1.18]) * 1e3,
    np.array([151.1, 92.68, 84.59, 82.92, 48.59, 75.69]) * 1e9,
    [0.005] * 6))
MATERIALS.update(_materials_from_table(
    ["Li Ni_0.6 Mn_0.2 Co_0.2 O_2", "Li_0.9 Ni_0.6 Mn_0.2 Co_0.2 O_2", "Li_0.8 Ni_0.6 Mn_0.2 Co_0.2 O_2",
     "Li_0.7 Ni_0.6 Mn_0.2 Co_0.2 O_2", "Li_0.6 Ni_0.6 Mn_0.2 Co_0.2 O_2", "Li_0.4 Ni_0.6 Mn_0.2 Co_0.2 O_2",
     "Li_0.3 Ni_0.6 Mn_0.2 Co_0.2 O_2"],
    np.array([4.76, 4.72, 4.71, 4.69, 4.63, 4.67, 4.67]) * 1e3,
    np.array([170, 156, 145, 137, 116, 76, 96]) * 1e9,
    [0.005] * 7))
MATERIALS.update(_materials_from_table(["Li_6 P S_5 Cl"], [1.64e3], [27.4e9], [0.01]))
MATERIALS.update(_materials_from_table(
    ["Steel_top", "Steel_bottom", "Cu"], np.array([7.85, 7.85, 8.96]) * 1e3,
    np.array([195, 195, 110]) * 1e9, [.04041, .02479, 0.01], mpl=False))
MATERIALS.update(_materials_from_table(["Buna-N 50A"], [1.171e3], [1.348e9], [0.00238125], mpl=False))

# Additional materials for voids and the transducer-transducer (direct contact) toy stack.
# WearPlate, Couplant_gel and PiezoBacking are initial guesses for fitting, not measured values.
MATERIALS["Air"] = Material("Air", density=1.204, sound_speed=343.0, thickness=1e-4)
MATERIALS["Couplant_gel"] = Material("Couplant_gel", density=1000.0, sound_speed=1500.0, thickness=10e-6,
                                     alpha0=20.0, alpha_power=1.0, name_mpl="Gel")
MATERIALS["WearPlate"] = Material("WearPlate", density=1800.0, sound_speed=2800.0, thickness=0.35e-3,
                                  alpha0=50.0, alpha_power=1.0, name_mpl="Wear plate")
MATERIALS["PiezoBacking"] = Material("PiezoBacking", density=7750.0, sound_speed=4350.0, thickness=0.0,
                                     name_mpl="PZT")


def material_table(materials=None):
    """
    Material library as a DataFrame, in the same layout as ``tmm_np.params``.

    Parameters
    ----------
    materials : dict[str, Material] or list[Material], optional
        Materials to tabulate. Default is ``MATERIALS``.

    Returns
    -------
    pandas.DataFrame
        One row per material, with ``name_mpl`` as the last column.
    """
    materials = MATERIALS if materials is None else materials
    materials = materials.values() if isinstance(materials, dict) else materials
    df = pd.DataFrame([m.to_dict() for m in materials])
    df = df.rename(columns={"alpha0": "attenuation", "modulus": "E"})
    df["Z"] = df["density"] * df["sound_speed"]
    return df[[c for c in df.columns if c != "name_mpl"] + ["name_mpl"]]


def stack_from_names(names, materials=None):
    """
    Build a layer stack (list of independent ``Material`` copies) from names.

    Parameters
    ----------
    names : list[str]
        Material names ordered from input to output.
    materials : dict[str, Material], optional
        Library to draw from. Default is ``MATERIALS``.

    Returns
    -------
    list[Material]
    """
    materials = MATERIALS if materials is None else materials
    return [materials[n].replace() for n in names]


def combine_layers(stack, indices, name=None, f=None):
    """
    Replace adjacent thin layers with one effective layer.

    The effective layer keeps the total thickness, the areal mass and the series
    stiffness of the layers it replaces, so its response matches theirs when every
    layer is much thinner than the wavelength (``wavelength_table`` regime ``thin film``)::

        D       = sum(d_i)
        rho_eff = sum(rho_i d_i) / D                 (areal mass rho * D is kept)
        D / M   = sum(d_i / M_i),  M_i = rho_i c_i^2 (springs in series, uniaxial strain)
        c_eff   = sqrt(M / rho_eff)
        alpha0  = sum(alpha_i(f_ref) d_i) / D        (total loss at f_ref is kept)
        n_eff   = sum(alpha_i d_i n_i) / sum(alpha_i d_i)   (loss-weighted exponent, approximate)

    The time of flight through the effective layer, D / c_eff, is not exactly the sum of
    d_i / c_i. The difference is small only in the thin-film limit, so do not combine
    layers whose echoes are resolved in time.

    Parameters
    ----------
    stack : list[Material]
        Layers ordered from input to output.
    indices : list[int]
        Adjacent layer indices to combine (e.g. ``[2, 3]``). Half-spaces (d = 0) are not allowed.
    name : str, optional
        Name of the effective layer. Default joins the layer names with ``'+'``.
    f : float, optional
        Frequency in Hz. If given, print a warning when the combined thickness is
        not below a tenth of the effective wavelength.

    Returns
    -------
    list[Material]
        New stack with the layers in ``indices`` replaced by one ``Material``.
        The input stack is not modified.
    """
    idx = sorted(indices)
    if idx != list(range(idx[0], idx[-1] + 1)): raise ValueError(f"layers {indices} are not adjacent")
    layers = [stack[i] for i in idx]
    if any(m.thickness <= 0 for m in layers): raise ValueError("cannot combine half-spaces (thickness 0)")

    d = np.array([m.thickness for m in layers])
    rho = np.array([m.density for m in layers])
    M = np.array([m.modulus for m in layers])
    D = d.sum()
    rho_eff = (rho * d).sum() / D
    M_eff = D / (d / M).sum()
    f_ref = layers[0].f_ref
    # attenuation of each layer evaluated at the common reference frequency
    loss = np.array([m.alpha0 * (f_ref / m.f_ref) ** m.alpha_power for m in layers]) * d
    alpha0 = loss.sum() / D
    alpha_power = (loss * [m.alpha_power for m in layers]).sum() / loss.sum() if loss.sum() > 0 else layers[0].alpha_power

    eff = Material(name or "+".join(m.name for m in layers), density=float(rho_eff),
                   sound_speed=float(np.sqrt(M_eff / rho_eff)), thickness=float(D),
                   alpha0=float(alpha0), alpha_power=float(alpha_power), f_ref=f_ref,
                   name_mpl=name or "+".join(m.name_mpl for m in layers))
    if f is not None and D >= eff.wavelength(f) / 10:
        print(f"Warning: combined thickness {D * 1e6:.3g} um is not below lambda/10 = "
              f"{eff.wavelength(f) / 10 * 1e6:.3g} um at {f / 1e6:.3g} MHz; the effective layer is approximate.")
    return list(stack[:idx[0]]) + [eff] + list(stack[idx[-1] + 1:])


def wavelength_table(stack, f, feature_sizes=None, pulse_cycles=3.0, verbose=True):
    """
    Compare the wavelength in each stack material with its thickness and feature size.

    Regimes used for the ``layer_regime`` column (d = thickness, lam = wavelength):

    * ``half-space`` : d = 0, only the impedance enters.
    * ``thin film`` : d < lam / 10. The layer acts as a lumped mass (rho * d) plus a
      spring (M / d); c and rho cannot be separated, so combine it with neighbours
      or fix one of them.
    * ``interference`` : lam / 10 <= d < pulse length / 2. Echoes from the two faces
      overlap in time; the layer is resolved only through the spectrum.
    * ``resolved`` : d >= pulse length / 2 = pulse_cycles * lam / 2. Front and back
      echoes are separate in time.

    Regimes used for the ``feature_regime`` column (a = feature size, k a = 2 pi a / lam):

    * ``effective medium`` : k a < 0.3. Features (particles, pores, cracks) only change
      the average rho, c and attenuation (Rayleigh scattering, alpha ~ f^4).
    * ``stochastic scattering`` : 0.3 <= k a < 3. Strong, frequency-dependent
      scattering loss; expect large attenuation.
    * ``geometric`` : k a >= 3. Features reflect like interfaces and can give their own
      echoes (e.g. a delamination wider than the beam footprint along the beam axis).

    Parameters
    ----------
    stack : list[Material]
        Layers ordered from input to output (e.g. from ``stack_from_names``).
    f : float
        Frequency in Hz, usually the transducer centre frequency.
    feature_sizes : dict[str, float] or list[float], optional
        Estimated feature size in m for each material (particle size, pore or crack
        size, grain size), keyed by material name or given in stack order.
        Missing entries are left blank.
    pulse_cycles : float, optional
        Pulse length in cycles, used for the ``resolved`` threshold. Default 3.
    verbose : bool, optional
        Print the table. Default True.

    Returns
    -------
    pandas.DataFrame
        One row per layer with sound speed, wavelength, thickness, d / lam, the
        two-way attenuation loss through the layer in dB, and the two regimes.
    """
    if isinstance(feature_sizes, (list, tuple, np.ndarray)):
        feature_sizes = {i: a for i, a in enumerate(feature_sizes)}
    feature_sizes = feature_sizes or {}
    rows = []
    for i, m in enumerate(stack):
        lam = m.wavelength(f)
        d = m.thickness
        if d == 0: layer_regime = "half-space"
        elif d < lam / 10: layer_regime = "thin film"
        elif d < pulse_cycles * lam / 2: layer_regime = "interference"
        else: layer_regime = "resolved"
        a = feature_sizes.get(m.name, feature_sizes.get(i))
        ka = 2 * np.pi * a / lam if a is not None else np.nan
        if a is None: feature_regime = ""
        elif ka < 0.3: feature_regime = "effective medium"
        elif ka < 3: feature_regime = "stochastic scattering"
        else: feature_regime = "geometric"
        alpha = m.alpha0 * (f / m.f_ref) ** m.alpha_power
        rows.append({"layer": i, "name": m.name, "c (m/s)": m.sound_speed, "lambda (um)": lam * 1e6,
                     "d (um)": d * 1e6, "d/lambda": d / lam, "loss 2-way (dB)": 2 * 8.686 * alpha * d,
                     "layer_regime": layer_regime,
                     "feature (um)": a * 1e6 if a is not None else np.nan, "ka": ka,
                     "feature_regime": feature_regime})
    df = pd.DataFrame(rows)
    if verbose:
        print(f"f = {f / 1e6:.3g} MHz, pulse = {pulse_cycles:g} cycles")
        with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 200):
            print(df.to_string(index=False))
    return df


# -----------------------------------------------------------------------------
# Fit parameters
# -----------------------------------------------------------------------------

@dataclass
class FitParam:
    """
    One fitted quantity with box bounds, and optionally a prior.

    Inside the fitters the optimizer works with an unbounded variable u:

    * ``transform='tanh'`` : value = lower + (upper - lower) * (tanh(u) / 2 + 0.5),
      the bounded activation used in ``morlet_fitter.py``. For properties with
      physical bounds and a nominal value near the middle of the range.
    * ``transform='log'`` : the same bounded map applied to log(value), so steps are
      relative. For scale parameters spanning orders of magnitude (interface
      compliance, attenuation, gap thickness). Requires lower > 0.
    * ``transform='none'`` : value = u, unbounded (e.g. phases).

    ``TMMFitter`` only uses ``value``, ``lower``, ``upper`` and ``fit`` (always tanh).
    The other fields are used by ``RecordFitter`` (``tmm_records.py``).

    Parameters
    ----------
    value : float
        Initial (nominal) value in SI units.
    lower, upper : float
        Bounds.
    fit : bool, optional
        If False the value is held fixed. Default True.
    prior_sigma : float, optional
        Width of a Gaussian prior centred on ``value``: the loss gets
        ((v - value) / prior_sigma)^2, or ((log v - log value) / prior_sigma)^2 for
        ``transform='log'`` (prior_sigma is then a relative width). None: no prior.
    transform : str, optional
        ``'tanh'`` (default), ``'log'`` or ``'none'``.
    per_record : bool, optional
        One value per record instead of one shared value. Default False.
    sparsity : float, optional
        Weight of an L1 penalty that pulls the value towards ``lower`` (used for
        defect strengths, whose lower bound means "no defect"). Default 0.
    step : float, optional
        Initial optimizer step: physical units for 'tanh' / 'none', relative (log) units
        for 'log'. Default chosen by the fitter.
    """
    value: float
    lower: float
    upper: float
    fit: bool = True
    prior_sigma: float | None = None
    transform: str = "tanh"
    per_record: bool = False
    sparsity: float = 0.0
    step: float | None = None

    def __post_init__(self):
        if self.transform not in ("tanh", "log", "none"): raise ValueError(f"unknown transform {self.transform!r}")
        if self.transform == "log" and self.lower <= 0: raise ValueError("transform='log' needs lower > 0")
        if self.transform != "none" and not self.lower <= self.value <= self.upper:
            raise ValueError(f"FitParam value {self.value} outside [{self.lower}, {self.upper}]")

    def replace(self, **changes):
        """Return a copy with the given fields changed."""
        return replace(self, **changes)


# material properties the fitter knows about, in Material field names
MATERIAL_FIT_KEYS = ("sound_speed", "density", "thickness", "alpha0", "alpha_power")


def default_fit_params(material):
    """
    Default bounds for fitting one layer.

    Thickness and the attenuation exponent are fixed by default: thickness is
    degenerate with sound speed in the time of flight, and the exponent is set
    from the frequency surrogate (stage B of the fitter).

    Parameters
    ----------
    material : Material
        The layer's initial guess.

    Returns
    -------
    dict[str, FitParam]
    """
    c, rho, d = material.sound_speed, material.density, material.thickness
    a0 = max(material.alpha0, 0.0)
    return {
        "sound_speed": FitParam(c, 0.5 * c, 1.6 * c),
        "density": FitParam(rho, 0.4 * rho, 2.5 * rho),
        "thickness": FitParam(d, 0.7 * d, 1.3 * d + 1e-9, fit=False),
        "alpha0": FitParam(a0, 0.0, max(10 * a0, 2000.0)),
        "alpha_power": FitParam(min(max(material.alpha_power, 0.5), 2.5), 0.5, 2.5, fit=False),
    }


# -----------------------------------------------------------------------------
# Signal and acquisition
# -----------------------------------------------------------------------------

@dataclass
class SignalConfig:
    """
    Time axis and default input pulse.

    Parameters
    ----------
    dt : float
        Sampling interval in s. Acquisition parameter ``dt`` (``1 / f_s``).
        Default 2e-9 s (f_s = 500 MHz).
    n_samples : int
        Samples per waveform. Acquisition parameter ``samples``. Default 10000.
    t_start : float
        Time of the first sample in s. Acquisition parameter ``measureDelay``
        (us). Default 0. Negative values put the pulse centre inside the record,
        as in the SS_echo_model notebook.
    f0 : float
        Centre frequency of the default Morlet pulse in Hz. Acquisition
        parameter ``transducerFrequency`` (MHz). Default 2.25e6.
    sigma : float
        Gaussian width of the Morlet pulse in s. Default 0.25e-6.
    t0 : float
        Pulse centre in s. Default 0.
    phase : float
        Carrier phase in rad. Default 0.
    amplitude : float
        Pulse amplitude (mV for comparison with data). Default 1.
    pad_before, pad_after : int or None
        Zero padding (samples) added before the FFT so late echoes do not wrap
        around. ``pad_after=None`` pads to twice the record length.
    """
    dt: float = 2e-9
    n_samples: int = 10000
    t_start: float = 0.0
    f0: float = 2.25e6
    sigma: float = 0.25e-6
    t0: float = 0.0
    phase: float = 0.0
    amplitude: float = 1.0
    pad_before: int = 0
    pad_after: int | None = None

    def __post_init__(self):
        if self.pad_after is None: self.pad_after = self.n_samples

    @property
    def f_s(self):
        """Sampling frequency in Hz."""
        return 1.0 / self.dt

    @property
    def n_total(self):
        """Padded length used for the FFT."""
        return self.n_samples + self.pad_before + self.pad_after

    @property
    def time(self):
        """Time axis in s, shape (n_samples,)."""
        return self.t_start + np.arange(self.n_samples) * self.dt

    @classmethod
    def from_sqlite_parameters(cls, parameters, **overrides):
        """
        Build from acquisition parameters (see the module docstring table).

        Parameters
        ----------
        parameters : dict
            ``AcousticSQlite.parameters`` or ``AcousticDatabase.parameters``.
        **overrides
            Fields to set explicitly.

        Returns
        -------
        SignalConfig
        """
        values = dict(
            dt=float(_param_value(parameters, "dt", 2e-9)),
            n_samples=int(_param_value(parameters, "samples", 10000)),
            t_start=float(_param_value(parameters, "measureDelay", 0.0)) * 1e-6,
            f0=float(_param_value(parameters, "transducerFrequency", 2.25)) * 1e6,
        )
        values.update(overrides)
        return cls(**values)

    def to_dict(self):
        return asdict(self)


@dataclass
class AcquisitionConfig:
    """
    Oscilloscope range and preprocessing filter.

    Parameters
    ----------
    voltage_range : float or None
        Total oscilloscope range in V. Acquisition parameter ``voltageRange``
        ("1 V = [-0.5 V, 0.5 V]"). Default 2.0, i.e. +-1000 mV. None disables
        the voltage cutoff.
    volts_to_units : float
        Scale from V to the waveform units. Default 1000 (waveforms in mV).
    lower_fs_coeff : float
        Highpass corner as a fraction of f_s. Default 1/250 (2 MHz at 500 MHz),
        same as ``AcousticDatabase.setup_preprocessed_data``.
    upper_fs_coeff : float
        Lowpass corner as a fraction of f_s. Default 1/5 (100 MHz at 500 MHz).
    filter_order : int
        Butterworth order. Default 3.
    clip_tolerance : float
        Relative tolerance for detecting saturated samples. Default 1e-3.
    """
    voltage_range: float | None = 2.0
    volts_to_units: float = 1000.0
    lower_fs_coeff: float = 1 / 250
    upper_fs_coeff: float = 1 / 5
    filter_order: int = 3
    clip_tolerance: float = 1e-3

    @property
    def clip_level(self):
        """Saturation level in waveform units (voltage_range / 2 * volts_to_units)."""
        return None if self.voltage_range is None else self.voltage_range / 2 * self.volts_to_units

    def filter_band(self, f_s):
        """Bandpass corners (Hz) for sampling frequency ``f_s``."""
        return f_s * self.lower_fs_coeff, f_s * self.upper_fs_coeff

    @classmethod
    def from_sqlite_parameters(cls, parameters, **overrides):
        """
        Build from acquisition parameters (see the module docstring table).

        Parameters
        ----------
        parameters : dict
            ``AcousticSQlite.parameters`` or ``AcousticDatabase.parameters``.
        **overrides
            Fields to set explicitly.

        Returns
        -------
        AcquisitionConfig
        """
        values = dict(voltage_range=float(_param_value(parameters, "voltageRange", 2.0)))
        values.update(overrides)
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def parse_sweep_parameters(parameters):
    """
    Parse the ``sweepParams`` acquisition parameter.

    Parameters
    ----------
    parameters : dict
        Acquisition parameters.

    Returns
    -------
    tuple[str, numpy.ndarray]
        Swept parameter name and its values in collection order.
    """
    sweep = _param_value(parameters, "sweepParams") or _param_value(parameters, "sweepParameters")
    if sweep is None: raise KeyError("No sweepParams in parameters")
    sweep = ast.literal_eval(sweep) if isinstance(sweep, str) else sweep
    key = next(iter(sweep))
    return key, np.asarray(sweep[key], dtype=float)
