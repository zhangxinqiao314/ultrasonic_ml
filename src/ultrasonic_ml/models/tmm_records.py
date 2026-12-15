"""
Fit the transfer matrix model (TMM) to records of shape (N, C, T), on CPU or GPU.

A record is one acquisition: C waveform channels (transmission and echo from each
side) over T time samples. Scan positions, sweep points and repeat pulses are all
flattened into N records; per-record values such as pressure or time are carried
as covariates (``RecordData.covariates``).

Forward model for record n and channel c (direction d, kind transmission / echo)::

    X_c(f)  = source spectrum: a Morlet pulse, or a reference spectrum deconvolved
              from a reference measurement (``ReferenceSource``)
    H_c(f)  = 1 / T_00 (transmission) or T_10 / T_00 (echo) of the stack in direction d,
              including defect elements (``tmm_elements.py``)
    y_hat   = irfft( X_c * H_c * |H_bandpass|^2 )

Every quantity that can be fitted has an address and a ``FitParam``::

    'layer3.sound_speed'        layer property (Material field)
    'interface4.compliance'     interface element parameter
    'damage3.porosity'          damage model parameter
    'half_space.forward.phase'  input half-space phase (or '.delay')
    'source.<channel>.<key>'    source parameter (Morlet: amplitude, f_c, sigma, t0, phase;
                                reference: gain, delay)
    'surrogate.<address>.coefficient'   covariate surrogate coefficient

Anything without a ``FitParam`` (or with ``fit=False``) stays at the model's value,
so a single property can be fitted with everything else fixed.

Loss::

    L = mean_n sum_c w_c ||m (y_hat - y)||^2 / ||m y||^2          (normalized misfit)
        + spectral_weight * (log-spectral magnitude misfit, optional)
        + prior_weight * sum ((v - v_0) / sigma)^2                (Gaussian priors)
        + sum sparsity * (v - lower) / (upper - lower)            (defects off unless needed)

``m`` masks saturated samples, the echo main bang and anything outside the fit windows.
"""

import math
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
from scipy.ndimage import maximum_filter1d
from tqdm import tqdm

from .tmm import TransferMatrixModel, FIG_WIDTH
from .tmm_config import SignalConfig, AcquisitionConfig, FitParam, MATERIAL_FIT_KEYS, default_fit_params
from .tmm_fitter import main_bang_end, MATERIAL_STEPS, _channel_info

SIDES = ("forward", "reverse")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

@dataclass
class RecordData:
    """
    Measured records.

    Parameters
    ----------
    y : numpy.ndarray
        Preprocessed waveforms (mV), shape (N, C, T).
    raw : numpy.ndarray
        Unfiltered waveforms on the same time axis, shape (N, C, T); used to find
        saturated samples. Same as ``y`` when no raw data is available.
    time : numpy.ndarray
        Time axis in s, shape (T,).
    channels : list[str]
        Waveform labels, e.g. ``voltage_echo_reverse`` (must contain 'transmission'
        or 'echo', and 'reverse' for the reverse direction).
    covariates : dict[str, numpy.ndarray]
        Per-record values, each of shape (N,) (pressure, time_collected, swept values, X, Z, ...).
    parameters : dict
        Acquisition parameters (``AcousticDatabase.parameters`` or the SQLite parameters).
    bandpassed : bool
        True if ``y`` was bandpass filtered; the fitter then filters the model output the same way.
    acquisition : AcquisitionConfig
        Clip level and filter settings matching ``y``.
    """
    y: np.ndarray
    raw: np.ndarray
    time: np.ndarray
    channels: list
    covariates: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    bandpassed: bool = True
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)

    @property
    def dt(self): return float(self.time[1] - self.time[0])
    @property
    def n(self): return self.y.shape[-1]
    @property
    def n_records(self): return self.y.shape[0]

    @classmethod
    def from_arrays(cls, raw, time, channels, covariates=None, parameters=None, y=None, bandpass=True,
                    acquisition=None, crop=None):
        """
        Build from arrays in memory.

        Parameters
        ----------
        raw : array_like
            Waveforms (mV), shape (N, C, T), (C, T) or (T,).
        time : array_like
            Time in s, shape (T,).
        channels : list[str]
            Channel labels.
        covariates : dict[str, array_like], optional
            Per-record values (N,).
        parameters : dict, optional
            Acquisition parameters.
        y : array_like, optional
            Already preprocessed waveforms (skips the bandpass).
        bandpass : bool, optional
            Bandpass ``raw`` with the ``acquisition`` settings when ``y`` is not given. Default True.
        acquisition : AcquisitionConfig, optional
            Default from ``parameters`` (or the defaults).
        crop : tuple[int, int], optional
            Sample range kept after filtering.

        Returns
        -------
        RecordData
        """
        raw = np.asarray(raw, dtype=float)
        raw = raw.reshape((1,) * (3 - raw.ndim) + raw.shape)
        time = np.asarray(time, dtype=float)
        parameters = parameters or {}
        if acquisition is None:
            acquisition = AcquisitionConfig.from_sqlite_parameters(parameters) if parameters else AcquisitionConfig()
        if y is None:
            if bandpass:
                f_s = 1 / (time[1] - time[0])
                sos = sp_signal.butter(acquisition.filter_order, list(acquisition.filter_band(f_s)), btype="bandpass",
                                       fs=f_s, output="sos")
                y = sp_signal.sosfiltfilt(sos, raw, axis=-1)
            else:
                y = raw.copy()
            bandpassed = bandpass
        else:
            bandpassed = bandpass
        y = np.asarray(y, dtype=float).reshape(raw.shape)
        s = slice(*crop) if crop is not None else slice(None)
        cov = {k: np.asarray(v).reshape(-1) for k, v in (covariates or {}).items()}
        return cls(y[..., s], raw[..., s], time[s], list(channels), cov, parameters, bandpassed, acquisition)

    @classmethod
    def from_database(cls, db, records=None, group="preprocessed_data", dataset="waveforms", raw_group="raw_data",
                      covariates="all", crop=None):
        """
        Read records from an ``AcousticDatabase`` h5 file (any child class).

        The dataset ``(W, *middle, T)`` is flattened to ``(N, W, T)`` with
        ``N = prod(middle)`` in C order, so record ``n`` is ``np.unravel_index(n, middle)``.
        Covariates are the ``indexed_parameters`` datasets with shape ``middle`` (or
        ``middle[:1]``, broadcast), flattened the same way. For an
        ``AcousticRecordDatabase`` the layout is already ``(W, N, T)``.

        Parameters
        ----------
        db : AcousticDatabase
            Database with ``parameters`` loaded.
        records : array_like, optional
            Flattened record indices to read. Default all.
        group, dataset : str, optional
            Waveforms to fit. Default ``preprocessed_data/waveforms``.
        raw_group : str, optional
            Group with the raw waveforms, for saturation masks. Used only when its time
            axis can be matched (no first-break alignment). Default ``raw_data``.
        covariates : 'all', list[str] or None, optional
            ``indexed_parameters`` to load. Default all that match the record layout.
        crop : tuple[int, int], optional
            Sample range kept.

        Returns
        -------
        RecordData
        """
        params = db.parameters
        with db.open_h5("r") as h5:
            d = h5[group][dataset]
            middle = d.shape[1:-1]
            n_all = int(np.prod(middle)) if middle else 1
            idx = np.arange(n_all) if records is None else np.asarray(records, dtype=int).reshape(-1)
            y = cls._read_records(d, middle, idx)
            attrs = dict(d.attrs)
            time = np.asarray(attrs.get("time_array", params["time_array"]), dtype=float) * 1e-9   # stored in ns
            bandpassed = "lower_fs_coeff" in attrs
            raw = y
            if raw_group in h5 and dataset in h5[raw_group] and not attrs.get("align_first_break", False):
                r = h5[raw_group][dataset]
                start = int(attrs.get("crop", (0, r.shape[-1]))[0])
                if r.shape[:-1] == d.shape[:-1] and r.shape[-1] >= start + y.shape[-1]:
                    raw = cls._read_records(r, middle, idx)[..., start:start + y.shape[-1]]
            cov = {}
            if covariates is not None and "indexed_parameters" in h5:
                grp = h5["indexed_parameters"]
                names = list(grp) if covariates == "all" else list(covariates)
                for k in names:
                    v = grp[k][()]
                    if v.dtype.kind not in "biuf": continue
                    if v.shape == middle: cov[k] = v.reshape(-1)[idx]
                    elif middle and v.shape == middle[:1]: cov[k] = np.broadcast_to(v.reshape((-1,) + (1,) * (len(middle) - 1)), middle).reshape(-1)[idx]
                    elif covariates != "all": raise ValueError(f"indexed_parameters/{k} has shape {v.shape}, records have {middle}")
        acq = AcquisitionConfig.from_sqlite_parameters(params, **{k: float(attrs[k]) for k in
                                                                  ("lower_fs_coeff", "upper_fs_coeff") if k in attrs},
                                                       **({"filter_order": int(attrs["filter_order"])} if "filter_order" in attrs else {}))
        s = slice(*crop) if crop is not None else slice(None)
        return cls(y[..., s], raw[..., s], time[s], list(params["waveform_labels"]), cov, params, bandpassed, acq)

    @staticmethod
    def _read_records(d, middle, idx):
        """Read flattened records ``idx`` of an h5 dataset (W, *middle, T) as (N, W, T)."""
        if len(idx) == int(np.prod(middle) if middle else 1):
            arr = d[()].reshape(d.shape[0], -1, d.shape[-1])[:, idx]
        else:
            arr = np.stack([d[(slice(None),) + np.unravel_index(int(i), middle) + (slice(None),)] for i in idx], 1)
        return np.ascontiguousarray(np.moveaxis(arr, 0, 1), dtype=float)

    def select(self, records=None, channels=None):
        """
        Subset of records and / or channels.

        Parameters
        ----------
        records : array_like, optional
            Record indices.
        channels : list[str], optional
            Channel labels.

        Returns
        -------
        RecordData
        """
        n = slice(None) if records is None else np.asarray(records).reshape(-1)
        c = slice(None) if channels is None else [self.channels.index(ch) for ch in channels]
        return RecordData(self.y[n][:, c], self.raw[n][:, c], self.time, self.channels if channels is None else list(channels),
                          {k: v[n] for k, v in self.covariates.items()}, self.parameters, self.bandpassed, self.acquisition)


# -----------------------------------------------------------------------------
# Sources
# -----------------------------------------------------------------------------

class MorletSource:
    """
    Morlet (Gabor) pulse source with fitted parameters.

    Parameters
    ----------
    f_c, sigma, t0 : float
        Centre frequency (Hz), Gaussian width (s) and centre time (s).
    amplitude, phase : float, optional
        Initial amplitude (mV) and phase (rad). Amplitude and phase are initialized
        from the data by linear least squares when fitted.
    fit : tuple[str], optional
        Keys to fit. Default ``('amplitude', 'phase', 't0')``.
    per_record : bool, optional
        One value per record. Default True.
    """
    keys = ("amplitude", "f_c", "sigma", "t0", "phase")

    def __init__(self, f_c, sigma, t0, amplitude=1.0, phase=0.0, fit=("amplitude", "phase", "t0"), per_record=True):
        self.values = {"amplitude": float(amplitude), "f_c": float(f_c), "sigma": float(sigma), "t0": float(t0), "phase": float(phase)}
        self.fit, self.per_record = set(fit), per_record

    def fit_params(self, time):
        """Default ``FitParam`` per key."""
        v = self.values
        mk = lambda key, lo, hi, **kw: FitParam(float(np.clip(v[key], lo, hi)), lo, hi, fit=key in self.fit,
                                                per_record=self.per_record, **kw)
        return {"amplitude": mk("amplitude", 0.0, max(20 * abs(v["amplitude"]), 1e-6)),
                "f_c": mk("f_c", 0.2 * v["f_c"], 3 * v["f_c"]),
                "sigma": mk("sigma", 0.1 * v["sigma"], 10 * v["sigma"]),
                "t0": mk("t0", float(time[0]) - 3e-6, float(time[-1])),
                "phase": FitParam(v["phase"], -math.inf, math.inf, fit="phase" in self.fit, transform="none",
                                  per_record=self.per_record, step=2e-2)}

    def spectrum(self, model, values):
        """Source spectrum rfft(pad(pulse)), shape (B, F)."""
        x = model.morlet_pulse(values["f_c"], values["sigma"], values["t0"], values["amplitude"], values["phase"])
        return torch.fft.rfft(model.pad_signal(x), n=model.signal.n_total)


class ReferenceSource:
    """
    Source spectrum deconvolved from a reference measurement.

    The reference waveform was recorded through a known stack (e.g. the cell holder
    without the cell, or one rod with air at its far end for an echo reference).
    Its source spectrum S(f) is estimated by masked least squares,

        min_S  ||m (irfft(S H_ref |H_bp|^2) - y_ref)||^2 + ridge ||S||^2,

    over the filter band (initialized with Wiener deconvolution). The measured stack
    is then predicted as ``S H_stack``. Transducer, pulser and the parts of the stack
    shared with the reference cancel. Only a gain and a delay can be fitted
    (``fit_gain``, ``fit_delay``), for coupling or trigger differences.

    Parameters
    ----------
    waveform : array_like
        Reference waveform (mV), shape (T_ref,), preprocessed like the data.
    time : array_like
        Its time axis (s). Interpolated onto the data time axis if different.
    stack : list[Material]
        Layers of the reference measurement (input half-space first).
    kind : str, optional
        ``'transmission'`` or ``'echo'``. Default ``'transmission'``.
    reverse : bool, optional
        Reference sent from the last layer of ``stack``. Default False.
    raw : array_like, optional
        Raw reference waveform for the saturation mask.
    fit_window : tuple[float, float], optional
        Time window (s) of the reference used in the deconvolution.
    echo_start : 'auto', float or None, optional
        Start of the usable echo (main bang masked) for ``kind='echo'``. Default 'auto'.
    guard : float, optional
        Time (s) masked around saturated samples and after the main bang. Default 0.3 us.
    ridge : float, optional
        Relative ridge regularization. Default 1e-3.
    interfaces, damage : dict, optional
        Defect elements of the reference stack.
    fit_gain, fit_delay : bool, optional
        Fit a gain / delay relative to the reference. Default False.
    per_record : bool, optional
        Gain and delay per record. Default False (shared).
    """
    keys = ("gain", "delay")

    def __init__(self, waveform, time, stack, kind="transmission", reverse=False, raw=None, fit_window=None,
                 echo_start="auto", guard=0.3e-6, ridge=1e-3, interfaces=None, damage=None,
                 fit_gain=False, fit_delay=False, per_record=False):
        self.waveform, self.time = np.asarray(waveform, dtype=float).ravel(), np.asarray(time, dtype=float)
        self.raw = None if raw is None else np.asarray(raw, dtype=float).ravel()
        self.stack, self.kind, self.reverse = list(stack), kind, reverse
        self.fit_window, self.echo_start, self.guard, self.ridge = fit_window, echo_start, guard, ridge
        self.interfaces, self.damage = interfaces or {}, damage or {}
        self.fit_gain, self.fit_delay, self.per_record = fit_gain, fit_delay, per_record
        self.S = None

    def fit_params(self, time):
        """Default ``FitParam`` for gain and delay."""
        return {"gain": FitParam(1.0, 0.05, 20.0, fit=self.fit_gain, transform="log", per_record=self.per_record),
                "delay": FitParam(0.0, -0.5e-6, 0.5e-6, fit=self.fit_delay, per_record=self.per_record, step=1e-9)}

    def estimate(self, model, bandpass=True, iterations=200):
        """
        Estimate the source spectrum on the model's frequency grid.

        Parameters
        ----------
        model : TransferMatrixModel
            Fitting model (its signal config defines the grid and time axis).
        bandpass : bool, optional
            The reference is bandpass filtered (as the data). Default True.
        iterations : int, optional
            L-BFGS iterations. Default 200.

        Returns
        -------
        torch.Tensor
            Complex spectrum S, shape (F,), zero outside the filter band.
        """
        t = model.signal.time
        y = np.interp(t, self.time, self.waveform, left=0.0, right=0.0)
        raw = y if self.raw is None else np.interp(t, self.time, self.raw, left=0.0, right=0.0)
        ref = TransferMatrixModel(self.stack, model.signal, model.acquisition, model.device, model.dtype, model.dispersion,
                                  tuple(model.half_space_phase.values()), tuple(model.half_space_delay.values()),
                                  self.interfaces, self.damage)
        H_t, H_r = ref.responses(reverse=self.reverse)
        H = (H_t if self.kind == "transmission" else H_r).reshape(-1)
        if bandpass: H = H * model.bandpass_response.to(model.cdtype)

        mask = _record_mask(raw[None, None], y[None, None], t, model.acquisition, [self.kind], self.fit_window and {0: self.fit_window},
                            self.echo_start if self.kind == "echo" else None, self.guard, 5e-6)[0, 0]
        f = model.freqs
        lo, hi = model.acquisition.filter_band(model.signal.f_s) if bandpass else (0.0, float(f[-1]))
        band = (f > 0) & (f >= lo) & (f <= hi) & (H.abs() > 1e-6 * H.abs().max())   # unfiltered data: whole spectrum
        yt, mt = model.as_tensor(y), model.as_tensor(mask)
        scale = (mt * yt ** 2).sum().sqrt().clamp_min(1e-12)
        Y = torch.fft.rfft(model.pad_signal(yt * mt / scale), n=model.signal.n_total)
        S0 = (Y * H.conj() / (H.abs() ** 2 + 1e-2 * H.abs().max() ** 2))[band]
        z = torch.nn.Parameter(torch.view_as_real(S0).clone())
        H_band = H[band]
        full = torch.zeros_like(H)

        def loss_fn():
            S = full.index_put((band.nonzero()[:, 0],), torch.view_as_complex(z))
            sim = model.unpad_signal(torch.fft.irfft(S * H, n=model.signal.n_total))
            mis = (mt * (sim - yt / scale) ** 2).sum()
            return mis + self.ridge * (z ** 2).sum() / (torch.view_as_real(S0) ** 2).sum().clamp_min(1e-30)

        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); l = loss_fn(); l.backward(); return l
        opt.step(closure)
        with torch.no_grad():
            S = full.index_put((band.nonzero()[:, 0],), torch.view_as_complex(z)) * scale
            sim = model.unpad_signal(torch.fft.irfft(S * H, n=model.signal.n_total))
            self.misfit = float((mt * (sim - yt) ** 2).sum() / (mt * yt ** 2).sum().clamp_min(1e-12))
            self.fit_result = {"time": t, "measured": y, "fit": model.to_numpy(sim), "mask": mask}
        self.S = S.detach()
        return self.S

    def spectrum(self, model, values):
        """Reference spectrum with gain and delay, shape (B, F)."""
        phase = torch.exp(-2j * math.pi * model.freqs[None] * values["delay"][:, None])
        return self.S[None] * values["gain"][:, None] * phase


# -----------------------------------------------------------------------------
# Covariate surrogates
# -----------------------------------------------------------------------------

class CovariateSurrogate:
    """
    A fitted parameter as a function of a per-record covariate (e.g. pressure).

    * ``kind='power'``  : v(x) = v_ref (x / x_ref)^m       (e.g. contact stiffness vs pressure)
    * ``kind='linear'`` : v(x) = v_ref (1 + b (x - x_ref) / x_ref)

    The parameter's own ``FitParam`` is the value at ``x_ref``; the coefficient
    (m or b) is fitted as ``'surrogate.<address>.coefficient'``, shared by all records.

    Parameters
    ----------
    covariate : str
        Name in ``RecordData.covariates``.
    kind : str, optional
        ``'power'`` (default) or ``'linear'``.
    x_ref : float, optional
        Reference covariate value. Default the median over the records.
    coefficient : FitParam, optional
        Initial value and bounds of m or b. Default 0 in [-3, 3].
    """

    def __init__(self, covariate, kind="power", x_ref=None, coefficient=None):
        if kind not in ("power", "linear"): raise ValueError("kind must be 'power' or 'linear'")
        self.covariate, self.kind, self.x_ref = covariate, kind, x_ref
        self.coefficient = coefficient or FitParam(0.0, -3.0, 3.0)

    def factor(self, x, coefficient):
        """Multiplicative factor v(x) / v_ref, shape (N,)."""
        if self.kind == "power": return (x / self.x_ref).clamp_min(1e-12) ** coefficient
        return 1 + coefficient * (x - self.x_ref) / self.x_ref


# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------

def default_params(model, layers=(), keys=None, elements=True, prior_sigma=None):
    """
    ``FitParam`` dictionary for ``RecordFitter``.

    Parameters
    ----------
    model : TransferMatrixModel
        Stack with nominal values (and defect elements).
    layers : list[int], optional
        Layers whose properties get ``FitParam`` entries (``default_fit_params`` bounds).
    keys : list[str], optional
        Only these properties are fitted (others listed with ``fit=False``). Default:
        the ``default_fit_params`` choice (sound speed, density, alpha0).
    elements : bool, optional
        Add every defect element of the model with its default bounds. Default True.
    prior_sigma : dict[str, float], optional
        Relative prior width per property key, e.g. ``{'sound_speed': 0.05}``
        (sigma = 5 % of the nominal value).

    Returns
    -------
    dict[str, FitParam]
    """
    out = {}
    for l in layers:
        for k, p in default_fit_params(model.layers[l]).items():
            if keys is not None: p = p.replace(fit=k in keys)
            if prior_sigma and k in prior_sigma: p = p.replace(prior_sigma=prior_sigma[k] * max(abs(p.value), 1e-12))
            out[f"layer{l}.{k}"] = p
    if elements:
        for prefix, items in (("interface", model.interfaces), ("damage", model.damage)):
            for l, e in items.items():
                for k, p in e.fit_params().items(): out[f"{prefix}{l}.{k}"] = p
    return out


# -----------------------------------------------------------------------------
# Results
# -----------------------------------------------------------------------------

@dataclass
class RecordFitResult:
    """
    Fitted values.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per address: median value (and std over records), bounds, prior,
        and ``near_bound`` (within 2 % of the range from a bound).
    values : dict[str, numpy.ndarray]
        Value per address, shape (N,) for per-record / covariate-dependent values, else (1,).
    loss : numpy.ndarray
        Normalized misfit per (record, channel).
    history : list[dict]
        Loss per epoch.
    """
    table: pd.DataFrame
    values: dict
    loss: np.ndarray
    history: list

    def save(self, path):
        """Save as JSON."""
        out = {"table": self.table.to_dict("list"), "values": {k: np.asarray(v).tolist() for k, v in self.values.items()},
               "loss": self.loss.tolist(), "history": self.history}
        with open(path, "w") as f: json.dump(out, f, default=float)

    @classmethod
    def load(cls, path):
        """Load a result saved with ``save``."""
        with open(path) as f: d = json.load(f)
        return cls(pd.DataFrame(d["table"]), {k: np.asarray(v) for k, v in d["values"].items()}, np.asarray(d["loss"]), d["history"])


# -----------------------------------------------------------------------------
# Fitter
# -----------------------------------------------------------------------------

DEFAULT_STEPS = {"f_c": 1e4, "sigma": 3e-9, "t0": 1e-9, "delay": 1e-9, "phase": 2e-2,
                 "porosity": 2e-3, "scatter_alpha": 1.0}
LOG_STEP = 2e-2            # relative step for transform='log'


class RecordFitter:
    """
    Fit TMM layer properties, defect elements and sources to ``RecordData``.

    Parameters
    ----------
    model : TransferMatrixModel
        Stack with nominal values and any defect elements. Its signal config is
        replaced to match the data time axis.
    data : RecordData
        Records (N, C, T).
    params : dict[str, FitParam], optional
        Fitted / prior-constrained quantities by address (see module docstring),
        e.g. from ``default_params``. Missing addresses stay at the model's values.
    sources : dict[str, MorletSource | ReferenceSource], optional
        Source per channel label. Default: a Morlet pulse per channel from the
        model's ``SignalConfig``, amplitude, phase and t0 fitted per record.
    tie : dict, optional
        ``{layer: owner}`` (all properties of ``layer`` follow ``owner``) or
        ``{address: address}``.
    surrogates : dict[str, CovariateSurrogate], optional
        Covariate dependence per address, e.g. ``{'interface4.compliance': CovariateSurrogate('pressure')}``.
    channel_weights : dict[str, float], optional
        Loss weight per channel. Default 1.
    fit_window : dict[str, tuple[float, float]], optional
        Time window (s) per channel that enters the loss.
    echo_start : 'auto', float or None, optional
        Start of the fitted echo (s); 'auto' masks the main bang. Default 'auto'.
    guard : float, optional
        Time (s) masked around saturated samples and after the main bang. Default 0.3 us.
    main_bang_search : float, optional
        Window (s) searched for the main bang. Default 5 us.
    prior_weight : float or 'auto', optional
        Weight of the Gaussian priors. 'auto' uses noise_level^2 / n_eff with a 5 %
        relative noise level and n_eff = 2 f0 x (unmasked duration) x channels, which
        makes the loss a scaled negative log posterior (MAP). Default 'auto'.
    spectral_weight : float, optional
        Weight of the log-spectral-magnitude misfit (attenuation sensitive). Default 0.
    bandpass : bool, optional
        Filter the model output like the data. Default ``data.bandpassed``.
    device, dtype : optional
        Override the model's device / dtype.
    pad_after : int, optional
        Zero padding for the FFT. Default the record length.
    progress : bool, optional
        Show progress bars. Default True.
    """

    def __init__(self, model, data, params=None, sources=None, tie=None, surrogates=None, channel_weights=None,
                 fit_window=None, echo_start="auto", guard=0.3e-6, main_bang_search=5e-6, prior_weight="auto",
                 spectral_weight=0.0, bandpass=None, device=None, dtype=None, pad_after=None, progress=True):
        self.progress = progress
        self.model = model.to(device or model.device, dtype or model.dtype)
        self.data = data
        f0 = self.model.signal.f0
        self.model.signal = SignalConfig(dt=data.dt, n_samples=data.n, t_start=float(data.time[0]), f0=f0,
                                         sigma=self.model.signal.sigma, t0=self.model.signal.t0,
                                         pad_after=data.n if pad_after is None else pad_after)
        self.model.acquisition = data.acquisition
        self.model.invalidate_cache(); self.model._cache.clear()
        self.device, self.dtype = self.model.device, self.model.dtype
        self.bandpass = data.bandpassed if bandpass is None else bandpass
        m = self.model

        self.channel_kinds = [_channel_info(c) for c in data.channels]
        self.directions = sorted({d for _, d in self.channel_kinds})
        weights = channel_weights or {}
        self.channel_weights = m.as_tensor([weights.get(c, 1.0) for c in data.channels])
        self.y = m.as_tensor(data.y)
        self.base_mask = m.as_tensor(_record_mask(data.raw, data.y, data.time, data.acquisition,
                                                  [k for k, _ in self.channel_kinds],
                                                  {data.channels.index(c): w for c, w in (fit_window or {}).items()},
                                                  echo_start, guard, main_bang_search))
        self.mask = self.base_mask

        # sources
        self.sources = {}
        for c in data.channels:
            src = (sources or {}).get(c)
            if src is None:
                s = m.signal
                t0 = s.t0 if data.time[0] <= s.t0 <= data.time[-1] else float(data.time[0]) + 4 * s.sigma
                src = MorletSource(f0, s.sigma, t0)
            if isinstance(src, ReferenceSource) and src.S is None: src.estimate(m, self.bandpass)
            self.sources[c] = src

        # parameters
        self.spec = dict(params or {})
        for c, src in self.sources.items():
            for k, p in src.fit_params(data.time).items(): self.spec.setdefault(f"source.{c}.{k}", p)
        self.surrogates = dict(surrogates or {})
        for addr, sur in self.surrogates.items():
            if addr not in self.spec: raise KeyError(f"surrogate on {addr!r}, which has no FitParam")
            x = data.covariates[sur.covariate]
            if sur.x_ref is None: sur.x_ref = float(np.median(x))
            self.spec[f"surrogate.{addr}.coefficient"] = sur.coefficient
        self.tie = self._expand_tie(tie or {})
        for addr in self.spec: self._check_address(addr)
        self._covariates = {k: m.as_tensor(v) for k, v in data.covariates.items()}
        self._u = {}
        for addr, p in self.spec.items(): self._set_raw(addr, p.value)
        self.prior_weight = self._auto_prior_weight() if prior_weight == "auto" else float(prior_weight)
        self.spectral_weight = spectral_weight
        self._spec_y = None
        self.results = {}
        self._grid_done = False
        self._init_sources()

    # -------------------------------------------------------------------------
    # Addresses and parametrization
    # -------------------------------------------------------------------------

    def _expand_tie(self, tie):
        """Expand ``{layer: owner}`` entries into address ties."""
        out = {}
        for k, v in tie.items():
            if isinstance(k, int):
                for addr in list(self.spec):
                    if addr.startswith(f"layer{v}."): out[f"layer{k}." + addr.split(".", 1)[1]] = addr
            else:
                out[k] = v
        return out

    def _check_address(self, addr):
        """Raise for addresses that do not exist in the model."""
        head, *rest = addr.split(".")
        L = len(self.model.layers)
        if head.startswith("layer"):
            if not 0 <= int(head[5:]) < L or rest[0] not in MATERIAL_FIT_KEYS: raise KeyError(f"unknown address {addr!r}")
        elif head.startswith("interface"):
            l = int(head[9:])
            if l not in self.model.interfaces or rest[0] not in self.model.interfaces[l].params:
                raise KeyError(f"{addr!r}: no such interface element (use model.set_interface)")
        elif head.startswith("damage"):
            l = int(head[6:])
            if l not in self.model.damage or rest[0] not in self.model.damage[l].params:
                raise KeyError(f"{addr!r}: no such damage model (use model.set_damage)")
        elif head == "half_space":
            if rest[0] not in SIDES or rest[1] not in ("phase", "delay"): raise KeyError(f"unknown address {addr!r}")
        elif head not in ("source", "surrogate"):
            raise KeyError(f"unknown address {addr!r}")

    def _set_raw(self, addr, value):
        """(Re)create the raw variable of ``addr`` from a value (scalar or (N,))."""
        p = self.spec[addr]
        n = self.data.n_records if p.per_record else 1
        v = self.model.as_tensor(np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy())
        u = self._inverse(v, p)
        self._u[addr] = torch.nn.Parameter(u) if p.fit else u

    @staticmethod
    def _forward_transform(u, p):
        if p.transform == "none": return u
        s = torch.tanh(u) / 2 + 0.5
        if p.transform == "tanh": return p.lower + (p.upper - p.lower) * s
        lo, hi = math.log(p.lower), math.log(p.upper)
        return torch.exp(lo + (hi - lo) * s)

    @staticmethod
    def _inverse(v, p):
        if p.transform == "none": return v.clone()
        if p.transform == "tanh": s = (v - p.lower) / (p.upper - p.lower)
        else:
            lo, hi = math.log(p.lower), math.log(p.upper)
            s = (torch.log(v.clamp_min(p.lower)) - lo) / (hi - lo)
        return torch.atanh(2 * s.clamp(1e-4, 1 - 1e-4) - 1)

    def raw_value(self, addr):
        """Value of ``addr`` without its covariate surrogate, shape (N,) or (1,)."""
        return self._forward_transform(self._u[addr], self.spec[addr])

    def value(self, addr):
        """
        Current value of an address, shape (N,) or (1,).

        Tied addresses return their owner's value; addresses with a surrogate are
        scaled by the covariate factor; addresses without a ``FitParam`` return None.
        """
        addr = self.tie.get(addr, addr)
        if addr not in self.spec: return None
        v = self.raw_value(addr)
        if addr in self.surrogates:
            sur = self.surrogates[addr]
            v = v * sur.factor(self._covariates[sur.covariate], self.raw_value(f"surrogate.{addr}.coefficient"))
        return v

    def fitted(self):
        """Addresses with ``fit=True``."""
        return [a for a, p in self.spec.items() if p.fit]

    def material_props(self):
        """Layer properties (B, L) for the forward model."""
        base = self.model.layer_tensors()
        props = {}
        for key, values in base.items():
            cols = []
            for l in range(len(self.model.layers)):
                v = self.value(f"layer{l}.{key}") if key in MATERIAL_FIT_KEYS else None
                cols.append(values[l].reshape(1) if v is None else v)
            cols = torch.broadcast_tensors(*cols)
            props[key] = torch.stack(cols, -1)
        return props

    def element_values(self):
        """Defect-element parameter overrides for ``TransferMatrixModel.responses``."""
        out = {}
        for prefix, items in (("interface", self.model.interfaces), ("damage", self.model.damage)):
            for l, e in items.items():
                for k in e.params:
                    v = self.value(f"{prefix}{l}.{k}")
                    if v is not None: out[f"{prefix}{l}.{k}"] = v
        return out

    def half_space(self, side):
        """Half-space phase and delay of one side (tensors or None for the model value)."""
        return self.value(f"half_space.{side}.phase"), self.value(f"half_space.{side}.delay")

    def source_values(self, channel):
        """Source parameters of one channel, each (B,)."""
        src = self.sources[channel]
        return {k: self.value(f"source.{channel}.{k}") for k in src.keys}

    # -------------------------------------------------------------------------
    # Forward model and loss
    # -------------------------------------------------------------------------

    def responses(self):
        """Stack responses {direction: (H_t, H_r)}, each (B, F)."""
        props, elements = self.material_props(), self.element_values()
        out = {}
        for d in self.directions:
            phase, delay = self.half_space(SIDES[d])
            out[d] = self.model.responses(props, reverse=bool(d), half_space_phase=phase, half_space_delay=delay,
                                          elements=elements)
        return out

    def forward(self, bandpass=None):
        """
        Simulated waveforms for all records and channels.

        Returns
        -------
        torch.Tensor
            Shape (B, C, T) with B = N or 1, before the voltage cutoff.
        """
        m = self.model
        bandpass = self.bandpass if bandpass is None else bandpass
        H_bp = m.bandpass_response.to(m.cdtype) if bandpass else 1.0
        H = self.responses()
        out = []
        for c, (kind, d) in zip(self.data.channels, self.channel_kinds):
            X = self.sources[c].spectrum(m, self.source_values(c))
            out.append(X * H[d][0 if kind == "transmission" else 1] * H_bp)
        B = max(o.shape[0] for o in out)
        y = torch.fft.irfft(torch.stack([o.expand(B, -1) for o in out], 1), n=m.signal.n_total)
        return m.unpad_signal(y)

    def predict(self, bandpass=None, cutoff=False):
        """
        Fitted waveforms as NumPy (N, C, T).

        Parameters
        ----------
        bandpass : bool, optional
            Apply the preprocessing bandpass. Default as the data.
        cutoff : bool, optional
            Clip at the oscilloscope range (what the scope would record). Default False.
        """
        with torch.no_grad():
            y = self.forward(bandpass)
            if cutoff: y = self.model.voltage_cutoff(y)
        return np.broadcast_to(self.model.to_numpy(y), self.data.y.shape)

    def _auto_prior_weight(self, noise_level=0.05):
        """noise_level^2 / n_eff, with n_eff = 2 f0 x unmasked duration x channels (see class docstring)."""
        duration = float(self.base_mask.sum(-1).mean()) * self.data.dt
        n_eff = max(2 * self.model.signal.f0 * duration * len(self.data.channels), 1.0)
        return noise_level ** 2 / n_eff

    def _spectral_terms(self, sim):
        """Log-spectral magnitude misfit per (record, channel) in the transducer band."""
        m = self.model
        f = m.to_numpy(m.freqs)
        if self._spec_y is None:
            self._band = m.as_tensor((f >= 0.3 * m.signal.f0) & (f <= 2.0 * m.signal.f0)) > 0
            Y = torch.fft.rfft(m.pad_signal(self.mask * self.y), n=m.signal.n_total).abs()[..., self._band]
            self._spec_eps = 1e-3 * Y.amax(-1, keepdim=True).clamp_min(1e-12)
            self._spec_y = torch.log(Y + self._spec_eps)
        S = torch.fft.rfft(m.pad_signal(self.mask * sim), n=m.signal.n_total).abs()[..., self._band]
        return ((torch.log(S + self._spec_eps) - self._spec_y) ** 2).mean(-1)

    def loss_terms(self):
        """
        Loss components.

        Returns
        -------
        dict[str, torch.Tensor]
            ``total``, ``waveform`` (N, C), ``spectral``, ``prior`` and ``sparsity``.
        """
        sim = self.forward()
        denom = (self.mask * self.y ** 2).sum(-1).clamp_min(1e-12)
        wave = (self.mask * (sim - self.y) ** 2).sum(-1) / denom
        total = (wave * self.channel_weights).sum(-1).mean()
        terms = {"waveform": wave}
        if self.spectral_weight:
            spec = self._spectral_terms(sim)
            terms["spectral"] = spec
            total = total + self.spectral_weight * (spec * self.channel_weights).sum(-1).mean()
        prior, sparsity = sim.new_zeros(()), sim.new_zeros(())
        for addr, p in self.spec.items():
            if not p.fit: continue
            if p.prior_sigma:
                v = self.raw_value(addr)
                z = (torch.log(v) - math.log(p.value)) if p.transform == "log" else (v - p.value)
                prior = prior + ((z / p.prior_sigma) ** 2).mean()
            if p.sparsity:
                v = self.raw_value(addr)
                s = ((torch.log(v) - math.log(p.lower)) / (math.log(p.upper) - math.log(p.lower)) if p.transform == "log"
                     else (v - p.lower) / (p.upper - p.lower))
                sparsity = sparsity + p.sparsity * s.mean()
        terms.update(prior=prior, sparsity=sparsity, total=total + self.prior_weight * prior + sparsity)
        return terms

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def _init_sources(self):
        """
        Linear initialization of source amplitudes / gains (and t0 / delay by cross-correlation).

        Morlet: the output is linear in A exp(i phase), so for every record and channel
        the best (amplitude, phase) follow from least squares on the two quadrature
        responses, at the lag that maximizes their matched energy (if t0 is fitted).
        Reference: the best gain (and delay) by least squares / cross-correlation.
        """
        m = self.model
        T = self.data.n
        with torch.no_grad():
            H = self.responses()
            H_bp = m.bandpass_response.to(m.cdtype) if self.bandpass else 1.0
            for c, (name, (kind, d)) in enumerate(zip(self.data.channels, self.channel_kinds)):
                src = self.sources[name]
                Hc = H[d][0 if kind == "transmission" else 1] * H_bp
                yc, mc = self.y[:, c], self.mask[:, c]
                if isinstance(src, MorletSource):
                    vals = self.source_values(name)
                    shift_t0 = f"source.{name}.t0" in self.fitted()
                    resp = []
                    for ph in (0.0, -math.pi / 2):
                        v = dict(vals, amplitude=torch.ones_like(vals["amplitude"]), phase=torch.full_like(vals["phase"], ph))
                        X = src.spectrum(m, v)
                        resp.append(m.unpad_signal(torch.fft.irfft(X * Hc, n=m.signal.n_total)).expand(yc.shape[0], -1))
                    lag = torch.zeros(yc.shape[0], dtype=torch.long, device=self.device)
                    if shift_t0:
                        n_fft = 2 * T
                        Y = torch.fft.rfft(yc * mc, n=n_fft)
                        corr = [torch.fft.irfft(Y * torch.fft.rfft(r, n=n_fft).conj(), n=n_fft) for r in resp]
                        lags = torch.fft.fftfreq(n_fft, 1 / n_fft, device=self.device).long()
                        t0_new = vals["t0"].expand(yc.shape[0])[:, None] + lags[None] * self.data.dt
                        p = self.spec[f"source.{name}.t0"]
                        score = corr[0] ** 2 + corr[1] ** 2
                        score = torch.where((t0_new >= p.lower) & (t0_new <= p.upper), score, torch.full_like(score, -1.0))
                        k = score.argmax(-1)
                        lag = lags[k]
                        resp = [torch.stack([torch.roll(r[n], int(lag[n])) for n in range(len(lag))]) for r in resp]
                        self._set_raw(f"source.{name}.t0", m.to_numpy(t0_new.gather(-1, k[:, None])[:, 0]) if self.spec[f"source.{name}.t0"].per_record
                                      else float(np.median(m.to_numpy(t0_new.gather(-1, k[:, None])[:, 0]))))
                    a = [(mc * r * yc).sum(-1) for r in resp]
                    G = [[(mc * resp[i] * resp[j]).sum(-1) for j in range(2)] for i in range(2)]
                    det = (G[0][0] * G[1][1] - G[0][1] * G[1][0]).clamp_min(1e-30)
                    p_ = (G[1][1] * a[0] - G[0][1] * a[1]) / det
                    q_ = (G[0][0] * a[1] - G[1][0] * a[0]) / det
                    amp, phase = m.to_numpy(torch.hypot(p_, q_)), m.to_numpy(torch.atan2(-q_, p_))
                    pa = self.spec[f"source.{name}.amplitude"]
                    if pa.fit or pa.value == 1.0:
                        hi = max(20 * float(amp.max()), 1e-6)
                        self.spec[f"source.{name}.amplitude"] = pa.replace(value=float(np.median(amp)), upper=hi)
                        self._set_raw(f"source.{name}.amplitude", amp if pa.per_record else float(np.median(amp)))
                    pp = self.spec[f"source.{name}.phase"]
                    if pp.fit: self._set_raw(f"source.{name}.phase", phase if pp.per_record else float(np.median(phase)))
                elif isinstance(src, ReferenceSource) and self.spec[f"source.{name}.gain"].fit:
                    sim = m.unpad_signal(torch.fft.irfft(src.S[None] * Hc, n=m.signal.n_total)).expand(yc.shape[0], -1)
                    g = ((mc * sim * yc).sum(-1) / (mc * sim ** 2).sum(-1).clamp_min(1e-30)).clamp(0.06, 19.0)
                    pg = self.spec[f"source.{name}.gain"]
                    self._set_raw(f"source.{name}.gain", m.to_numpy(g) if pg.per_record else float(np.median(m.to_numpy(g))))

    # -------------------------------------------------------------------------
    # Optimization
    # -------------------------------------------------------------------------

    def _lr(self, addr, lr_scale):
        """Adam learning rate for an address from its physical step size."""
        p = self.spec[addr]
        key = addr.rsplit(".", 1)[-1]
        if p.transform == "log":
            return lr_scale * (p.step or LOG_STEP) / ((math.log(p.upper) - math.log(p.lower)) / 2)
        if p.step is not None: step = p.step
        elif addr.startswith("layer") and key in MATERIAL_STEPS: step = MATERIAL_STEPS[key](abs(p.value))
        elif key == "amplitude": step = 2e-3 * p.upper
        elif key in DEFAULT_STEPS: step = DEFAULT_STEPS[key]
        else: step = 1e-3 * (p.upper - p.lower)
        if p.transform == "none": return lr_scale * step
        return lr_scale * step / ((p.upper - p.lower) / 2)

    def _grid_loss(self):
        """
        Data loss per record, shape (N,), for ``grid_search``.

        Channels whose source amplitude or gain is fitted use the scale-free misfit
        1 - <s,y>^2 / (|s|^2 |y|^2), so a stale amplitude does not bias the search.
        """
        sim = self.forward()
        m, y = self.mask, self.y
        yy = (m * y ** 2).sum(-1).clamp_min(1e-12)
        wave = (m * (sim - y) ** 2).sum(-1) / yy
        sy, ss = (m * sim * y).sum(-1), (m * sim ** 2).sum(-1).clamp_min(1e-30)
        free = wave.new_tensor([any(f"source.{c}.{k}" in self.fitted() for k in ("amplitude", "gain")) for c in self.data.channels])
        wave = torch.where(free.bool(), 1 - sy ** 2 / (ss * yy), wave)
        return (wave * self.channel_weights).sum(-1)

    def _default_grid_params(self, active):
        """Fitted defect-element addresses (interface / damage), the flat-gradient case."""
        return [a for a in active if a.startswith(("interface", "damage"))]

    def grid_search(self, params=None, n=13, passes=1, window=None):
        """
        Coarse grid search, one address at a time, before gradient descent.

        Defect elements start at "no defect", where the waveform barely depends on
        them (a weak spring only shifts the phase), so gradient descent plus the
        sparsity penalty can stay at the lower bound. Evaluating each address on a
        grid over its bounds (log-spaced for ``transform='log'``) puts it in the
        right basin. Per-record addresses pick the best grid value per record.
        Source amplitudes / gains are re-initialized afterwards.

        Parameters
        ----------
        params : list[str], optional
            Addresses to search. Default the fitted interface / damage addresses.
        n : int, optional
            Grid points per address. Default 13.
        passes : int, optional
            Sweeps over the addresses (coordinate descent). Default 1.
        window : dict, optional
            Fit windows per channel (as in ``fit``).

        Returns
        -------
        dict[str, numpy.ndarray]
            Chosen value(s) per address.
        """
        params = self._default_grid_params(self.fitted()) if params is None else list(params)
        self.mask = self._window_mask(window)
        chosen = {}
        with torch.no_grad():
            for _ in range(passes):
                for addr in params:
                    p = self.spec[addr]
                    grid = (np.geomspace(p.lower, p.upper, n) if p.transform == "log" else np.linspace(p.lower, p.upper, n))
                    current = self.model.to_numpy(self.raw_value(addr)).copy()          # (N,) or (1,)
                    candidates = [current] + [np.full_like(current, v) for v in grid]   # current value competes too
                    losses = []
                    for v in candidates:
                        self._set_raw(addr, v)
                        loss = self._grid_loss()
                        if p.sparsity:
                            vt = self.raw_value(addr)
                            s = ((torch.log(vt) - math.log(p.lower)) / (math.log(p.upper) - math.log(p.lower)) if p.transform == "log"
                                 else (vt - p.lower) / (p.upper - p.lower))
                            loss = loss + p.sparsity * s
                        losses.append(loss.expand(self.data.n_records))
                    losses = self.model.to_numpy(torch.stack(losses))                    # (n + 1, N)
                    values = np.stack([np.broadcast_to(c, (self.data.n_records,)) for c in candidates])
                    if p.per_record: best = values[losses.argmin(0), np.arange(self.data.n_records)]
                    else: best = values[int(losses.mean(1).argmin()), :1]
                    self._set_raw(addr, best if p.per_record else float(best[0]))
                    chosen[addr] = np.atleast_1d(best)
        self._init_sources()
        self.mask = self.base_mask
        self._grid_done = True
        return chosen

    def fit(self, epochs=500, params=None, window=None, lr_scale=1.0, lbfgs_steps=0, name=None, grid="auto"):
        """
        Optimize the fitted parameters.

        Parameters
        ----------
        epochs : int, optional
            Adam epochs (cosine learning-rate schedule). Default 500.
        params : list[str], optional
            Addresses to optimize in this call (others stay at their current values),
            e.g. ``['layer3.sound_speed']``. Default all with ``fit=True``.
        window : dict[str, tuple[float, float] | None], optional
            Fit windows (s) per channel for this call, combined with the base mask;
            None excludes a channel. Channels not listed keep the base mask.
            See ``peel_window``.
        lr_scale : float, optional
            Multiplier of all learning rates.
        lbfgs_steps : int, optional
            L-BFGS iterations after Adam. Default 0.
        name : str, optional
            Key in ``self.results``. Default ``'fit<k>'``.
        grid : 'auto', bool or list[str], optional
            Run ``grid_search`` first. ``'auto'`` (default): on the first call, for the
            active defect-element addresses. A list names the addresses to search.

        Returns
        -------
        RecordFitResult
        """
        active = self.fitted() if params is None else list(params)
        missing = [a for a in active if a not in self.spec or not self.spec[a].fit]
        if missing: raise KeyError(f"not fitted (no FitParam with fit=True): {missing}")
        if grid == "auto": grid = [] if self._grid_done else self._default_grid_params(active)
        elif grid is True: grid = self._default_grid_params(active)
        if grid: self.grid_search(list(grid), window=window)
        self.mask = self._window_mask(window)
        self._spec_y = None
        groups = [{"params": [self._u[a]], "lr": self._lr(a, lr_scale)} for a in active]
        history = []
        if epochs:
            opt = torch.optim.Adam(groups)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1), eta_min=0)
            for epoch in (bar := tqdm(range(epochs), desc=name or "fit", disable=not self.progress, mininterval=1.0)):
                opt.zero_grad()
                terms = self.loss_terms()
                terms["total"].backward()
                opt.step(); sched.step()
                history.append(self._record(epoch, terms))
                if epoch % 20 == 0: bar.set_postfix(loss=f"{history[-1]['total']:.4g}")
        if lbfgs_steps:
            opt = torch.optim.LBFGS([self._u[a] for a in active], lr=1.0, max_iter=lbfgs_steps, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad(); total = self.loss_terms()["total"]; total.backward(); return total
            opt.step(closure)
            with torch.no_grad(): history.append(dict(self._record(epochs, self.loss_terms()), lbfgs=True))
        result = self.snapshot(history)
        self.results[name or f"fit{len(self.results)}"] = result
        self.mask = self.base_mask
        return result

    @staticmethod
    def _record(epoch, terms):
        return {"epoch": epoch, "total": terms["total"].item(), "waveform": terms["waveform"].mean().item(),
                "prior": float(terms["prior"]), "sparsity": float(terms["sparsity"])}

    def _window_mask(self, window):
        """Base mask combined with per-channel windows."""
        if not window: return self.base_mask
        t = self.model.as_tensor(self.data.time)
        mask = self.base_mask.clone()
        for name, w in window.items():
            c = self.data.channels.index(name)
            mask[:, c] = 0 if w is None else mask[:, c] * ((t >= w[0]) & (t <= w[1]))
        return mask

    def snapshot(self, history=None):
        """Current values as a ``RecordFitResult``."""
        with torch.no_grad():
            terms = self.loss_terms()
            values = {a: self.model.to_numpy(self.value(a)) for a in self.spec}
            for a in self.tie: values[a] = self.model.to_numpy(self.value(a))
        rows = []
        for a, v in values.items():
            p = self.spec[self.tie.get(a, a)]
            rng = p.upper - p.lower
            med = float(np.median(v))
            near = p.fit and p.transform != "none" and math.isfinite(rng) and (
                min(med - p.lower, p.upper - med) < 0.02 * rng)
            rows.append({"address": a, "value": med, "std": float(np.std(v)) if v.size > 1 else 0.0, "nominal": p.value,
                         "lower": p.lower, "upper": p.upper, "fit": p.fit, "tied_to": self.tie.get(a, ""),
                         "prior_sigma": p.prior_sigma, "near_bound": bool(near)})
        return RecordFitResult(pd.DataFrame(rows), values, self.model.to_numpy(terms["waveform"]), history or [])

    def apply_to_model(self):
        """
        Write the fitted layer, element and half-space values (median over records) into the model.

        Sources and surrogate coefficients stay in the fitter.
        """
        with torch.no_grad():
            for l in range(len(self.model.layers)):
                changes = {}
                for k in MATERIAL_FIT_KEYS:
                    v = self.value(f"layer{l}.{k}")
                    if v is not None: changes[k] = float(v.median())
                if changes: self.model.update_layer(l, **changes)
            for prefix, items in (("interface", self.model.interfaces), ("damage", self.model.damage)):
                for l, e in items.items():
                    for k in e.params:
                        v = self.value(f"{prefix}{l}.{k}")
                        if v is not None: e.params[k] = float(v.median())
            for side in SIDES:
                phase, delay = self.half_space(side)
                if phase is not None: self.model.half_space_phase[side] = float(phase.median())
                if delay is not None: self.model.half_space_delay[side] = float(delay.median())
        self.model.invalidate_cache()

    # -------------------------------------------------------------------------
    # Layer peeling
    # -------------------------------------------------------------------------

    def interface_times(self, side="forward"):
        """
        Two-way travel time from the input side to every interface (current values).

        Parameters
        ----------
        side : str, optional
            ``'forward'`` (from layer 0) or ``'reverse'`` (from the last layer).

        Returns
        -------
        pandas.DataFrame
            ``interface`` (index l: between layers l-1 and l, original numbering),
            ``between``, ``echo_delay`` (s) and ``one_way`` (s).
        """
        with torch.no_grad(): props = {k: self.model.to_numpy(v.median(0).values if v.shape[0] > 1 else v[0])
                                       for k, v in self.material_props().items()}
        L = len(self.model.layers)
        order = list(range(L)) if side == "forward" else list(range(L - 1, -1, -1))
        rows, t = [], 0.0
        for j in range(1, L):
            t += props["thickness"][order[j - 1]] / props["sound_speed"][order[j - 1]]
            l = order[j] if side == "forward" else order[j - 1]
            rows.append({"interface": l, "between": f"{self.model.layers[order[j - 1]].name} | {self.model.layers[order[j]].name}",
                         "one_way": t, "echo_delay": 2 * t})
        return pd.DataFrame(rows)

    def source_time(self, channel):
        """Time (s) of the peak of the source pulse of a channel (median over records)."""
        with torch.no_grad():
            X = self.sources[channel].spectrum(self.model, self.source_values(channel))
            x = self.model.unpad_signal(torch.fft.irfft(X, n=self.model.signal.n_total))
            env = self.model.envelope(x)
        return float(np.median(self.data.time[self.model.to_numpy(env.argmax(-1))]))

    def peel_window(self, until, side="forward", margin=1e-6, t_entry=None):
        """
        Fit window for layer peeling: the echo of one side up to the echo of interface ``until``.

        Parameters
        ----------
        until : int
            Last interface (original index) whose echo is included.
        side : str, optional
            ``'forward'`` or ``'reverse'``.
        margin : float, optional
            Time (s) added after that echo (about the pulse length). Default 1 us.
        t_entry : float, optional
            Time (s) at which the pulse crosses the first interface. Default
            ``source_time`` of the echo channel (correct for reference sources and for
            Morlet sources referenced to the stack input).

        Returns
        -------
        dict[str, tuple | None]
            Window per channel for ``fit(window=...)``: the echo channel of ``side`` is
            limited; all other channels are excluded.
        """
        d = SIDES.index(side)
        echo = [c for c, (k, dd) in zip(self.data.channels, self.channel_kinds) if k == "echo" and dd == d]
        if not echo: raise ValueError(f"no echo channel for side {side!r}")
        times = self.interface_times(side).set_index("interface")["echo_delay"]
        t0 = self.source_time(echo[0]) if t_entry is None else t_entry
        end = t0 + float(times.loc[until]) + margin
        return {c: ((float(self.data.time[0]), end) if c in echo else None) for c in self.data.channels}

    # -------------------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------------------

    def plot_history(self, ax=None):
        """Loss history of every fit."""
        if ax is None: _, ax = plt.subplots(figsize=(8, 3))
        for name, res in self.results.items():
            if res.history: ax.semilogy([h["total"] for h in res.history], label=name)
        ax.set(xlabel="Epoch", ylabel="Loss", title="Loss history")
        ax.legend()
        return ax

    def plot_fits(self, records=None, channels=None, crop=None):
        """
        Measured vs fitted waveforms; masked samples shaded.

        Parameters
        ----------
        records : list[int], optional
            Records to show. Default up to 3 spread over the data.
        channels : list[str], optional
            Channels to show. Default all.
        crop : tuple[float, float], optional
            Time range in s.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
        """
        N = self.data.n_records
        records = np.unique(np.linspace(0, N - 1, min(N, 3)).astype(int)) if records is None else list(records)
        channels = self.data.channels if channels is None else channels
        pred, mask, t = self.predict(), self.model.to_numpy(self.base_mask), self.data.time * 1e6
        fig, ax = plt.subplots(len(records), len(channels), figsize=(FIG_WIDTH, 2.4 * len(records)), squeeze=False, sharex=True)
        for i, n in enumerate(records):
            for j, name in enumerate(channels):
                c = self.data.channels.index(name)
                a = ax[i, j]
                a.plot(t, self.data.y[n, c], lw=0.8, label="measured")
                a.plot(t, pred[n, c], lw=0.8, label="TMM fit")
                a.fill_between(t, 0, 1, where=~mask[n, c].astype(bool), color="grey", alpha=0.15,
                               transform=a.get_xaxis_transform(), label="masked")
                lim = 1.3 * np.abs(self.data.y[n, c] * mask[n, c]).max() + 1e-12
                a.set_ylim(-lim, lim)
                a.set_title(f"record {n} | {name.replace('voltage_', '')}", fontsize=10)
                if crop is not None: a.set_xlim(crop[0] * 1e6, crop[1] * 1e6)
        ax[0, 0].legend(fontsize=8)
        for a in ax[-1]: a.set_xlabel("Time (μs)")
        for a in ax[:, 0]: a.set_ylabel("mV")
        fig.tight_layout()
        return fig, ax

    def plot_params(self, addresses=None, covariate=None):
        """
        Per-record parameter values, against a covariate if given (with the surrogate curve).

        Parameters
        ----------
        addresses : list[str], optional
            Default all non-source addresses with more than one value.
        covariate : str, optional
            Covariate for the x axis. Default the record index.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
        """
        res = self.snapshot()
        if addresses is None:
            addresses = [a for a, v in res.values.items() if v.size > 1 and not a.startswith("source.")] or \
                        [a for a in res.values if not a.startswith(("source.", "surrogate."))]
        x = self.data.covariates[covariate] if covariate else np.arange(self.data.n_records)
        fig, ax = plt.subplots(1, len(addresses), figsize=(min(FIG_WIDTH, 4 * len(addresses)), 3.2), squeeze=False)
        for a, addr in zip(ax[0], addresses):
            v = np.broadcast_to(res.values[addr], x.shape)
            a.plot(x, v, ".", ms=4)
            a.set(title=addr, xlabel=covariate or "record")
        fig.tight_layout()
        return fig, ax

    def plot_reference(self, channel):
        """Reference waveform and the fit used to deconvolve its source spectrum."""
        src = self.sources[channel]
        if not isinstance(src, ReferenceSource): raise TypeError(f"{channel} has no reference source")
        r = src.fit_result
        fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3))
        ax.plot(r["time"] * 1e6, r["measured"], lw=0.8, label="reference")
        ax.plot(r["time"] * 1e6, r["fit"], lw=0.8, label=f"deconvolution fit (misfit {src.misfit:.3g})")
        ax.fill_between(r["time"] * 1e6, 0, 1, where=~r["mask"].astype(bool), color="grey", alpha=0.15,
                        transform=ax.get_xaxis_transform(), label="masked")
        ax.set(xlabel="Time (μs)", ylabel="mV", title=f"Reference source: {channel}")
        ax.legend(fontsize=8)
        return fig, ax


# -----------------------------------------------------------------------------
# Masks
# -----------------------------------------------------------------------------

def _record_mask(raw, y, time, acquisition, kinds, fit_window, echo_start, guard, main_bang_search):
    """
    Boolean loss mask (N, C, T): no saturation (+ guard), no echo main bang, fit windows.

    Parameters
    ----------
    raw, y : numpy.ndarray
        Raw and preprocessed waveforms (N, C, T).
    time : numpy.ndarray
        Time (s), (T,).
    acquisition : AcquisitionConfig
        Clip level and tolerance.
    kinds : list[str]
        'transmission' / 'echo' per channel.
    fit_window : dict[int, tuple[float, float]] or None
        Window per channel index.
    echo_start : 'auto', float or None
        Start of the fitted echo.
    guard, main_bang_search : float
        See ``RecordFitter``.
    """
    raw, y, t = np.asarray(raw), np.asarray(y), np.asarray(time)
    level = acquisition.clip_level
    sat = np.abs(raw) >= level * (1 - acquisition.clip_tolerance) if level else np.zeros(raw.shape, bool)
    g = max(int(round(guard / (t[1] - t[0]))), 0)
    if g and sat.any(): sat = maximum_filter1d(sat.astype(np.uint8), size=2 * g + 1, axis=-1).astype(bool)
    mask = ~sat
    for c, kind in enumerate(kinds):
        if fit_window and c in fit_window:
            lo, hi = fit_window[c]
            mask[:, c] &= ((t >= lo) & (t <= hi))[None]
        if kind == "echo" and echo_start is not None:
            for n in range(raw.shape[0]):
                start = echo_start if not isinstance(echo_start, str) else \
                    main_bang_end(raw[n, c], y[n, c], t, level, main_bang_search) + guard
                mask[n, c] &= t >= start
    return mask
