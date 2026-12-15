"""
Fit transfer matrix model (TMM) layer properties to ultrasonic sweep data (CPU or GPU).

Approach
--------
Physics-based inverse fit: the differentiable ``TransferMatrixModel`` is the
forward model and its parameters are found by gradient-based least squares
(Adam, optional L-BFGS polish) in PyTorch. All sweep points are fitted in one
batch on the chosen device.

Forward model for sweep point b and channel ch (direction d, kind transmission/echo)::

    x_bd   = Morlet(amplitude, f_c, sigma, t0, phase)_bd               # source, one per sweep point & direction
    theta_d(f) = phi_d + 2 pi f tau_d                                   # input half-space phase, one per direction
    y_hat  = gain_ch * irfft( H_ch(f; layers) * exp(-i k_ch theta_d) * |H_bandpass(f)|^2 * rfft(x_bd) )
             (k_ch = 1 for transmission, 2 for echo)

The half-space phase accounts for the unknown reference plane of the input
half-space (transducer). It is shared by all sweep points of one direction and
fitted from stage A on. Because echo and transmission pick it up with
different powers, it is not absorbed by the per-sweep source phase; it is only
constrained where both channels carry signal.

Loss (normalized, clip-aware)::

    L = sum_ch w_ch mean_b  || m * (y_hat - y) ||^2 / || m * y ||^2  +  smoothness of the sources across the sweep

``m`` excludes saturated samples (|raw| at the oscilloscope range, plus a guard
because the bandpass smears them), the echo main bang, and anything outside
``fit_window``.

Stages
------
A  per-frequency: each sweep point gets its own sound speed / density /
   attenuation (frequency independent within the pulse) for the fitted layers.
B  surrogate: the stage A values are summarized into the frequency model of
   each fitted layer, alpha(f) = alpha0 (f / f_ref)^n with Kramers-Kronig
   dispersion c(f). Used as the initial guess for stage C.
C  joint: one set of material parameters shared by all sweep points, with the
   power-law attenuation and dispersion applied at every FFT bin, so the
   frequency dependence is fitted from the full bandwidth of every pulse.

Identifiability notes
---------------------
* Thickness and sound speed are degenerate in the time of flight; thickness is
  fixed by default (``FitParam.fit``). Reverberation spacing (2 d / c) and
  reflection amplitudes (Z) separate them partially.
* The source amplitude per sweep point absorbs the absolute attenuation level of
  a single path; attenuation is constrained by the decay of reverberations and
  by the in-band spectral shape (stage C).
* Fit one or two layers at a time (``fit_layers``) and freeze them
  (``apply_to_model``) before fitting the next.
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

from .tmm import TransferMatrixModel, kramers_kronig_term, FIG_WIDTH
from .tmm_config import (SignalConfig, AcquisitionConfig, FitParam, MATERIAL_FIT_KEYS,
                         default_fit_params, parse_sweep_parameters)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def _channel_info(name):
    """(kind, direction index) from a waveform column name such as 'voltage_echo_reverse'."""
    kind = "echo" if "echo" in name else "transmission"
    return kind, 1 if "reverse" in name else 0


@dataclass
class SweepData:
    """
    Measured sweep waveforms.

    Parameters
    ----------
    y : numpy.ndarray
        Bandpassed waveforms (mV), shape (B, C, N).
    raw : numpy.ndarray
        Unfiltered waveforms (mV), shape (B, C, N); used to find saturated samples.
    time : numpy.ndarray
        Time axis in s, shape (N,).
    sweep_values : numpy.ndarray
        Swept parameter per sweep point, shape (B,) (Hz for ``transducerFrequency``).
    channels : list[str]
        Waveform column names, e.g. ``voltage_transmission_forward``.
    parameters : dict
        Acquisition parameters (see ``tmm_config`` module docstring).
    sweep_key : str
        Name of the swept parameter.
    """
    y: np.ndarray
    raw: np.ndarray
    time: np.ndarray
    sweep_values: np.ndarray
    channels: list
    parameters: dict = field(default_factory=dict)
    sweep_key: str = "transducerFrequency"

    @property
    def dt(self): return float(self.time[1] - self.time[0])
    @property
    def n(self): return self.y.shape[-1]
    @property
    def n_sweep(self): return self.y.shape[0]

    @staticmethod
    def bandpass(x, f_s, acquisition=None):
        """``sosfiltfilt`` bandpass with the ``AcquisitionConfig`` settings (as the h5 preprocessing)."""
        acq = AcquisitionConfig() if acquisition is None else acquisition
        sos = sp_signal.butter(acq.filter_order, list(acq.filter_band(f_s)), btype="bandpass", fs=f_s, output="sos")
        return sp_signal.sosfiltfilt(sos, x, axis=-1)

    @classmethod
    def from_arrays(cls, raw, time, sweep_values, channels, parameters=None, sweep_key="transducerFrequency",
                    crop=None, bandpass=True, acquisition=None, y=None):
        """
        Build from arrays already in memory (e.g. read from an h5 sweep database).

        Parameters
        ----------
        raw : array_like
            Waveforms (mV), shape (B, C, N) or (B, N) for one channel.
        time : array_like
            Time in s, shape (N,).
        sweep_values : array_like
            Swept parameter values, shape (B,).
        channels : list[str]
            Channel names (must contain 'transmission' or 'echo', and 'reverse' for reverse channels).
        parameters : dict, optional
            Acquisition parameters.
        sweep_key : str, optional
        crop : tuple[int, int], optional
            Sample range kept after filtering.
        bandpass : bool, optional
            Apply the preprocessing bandpass to ``raw``. Default True.
        acquisition : AcquisitionConfig, optional
            Filter settings.
        y : array_like, optional
            Already preprocessed waveforms; skips the bandpass.

        Returns
        -------
        SweepData
        """
        raw = np.asarray(raw, dtype=float)
        if raw.ndim == 2: raw = raw[:, None]
        time = np.asarray(time, dtype=float)
        if y is None: y = cls.bandpass(raw, 1 / (time[1] - time[0]), acquisition) if bandpass else raw.copy()
        y = np.asarray(y, dtype=float).reshape(raw.shape)
        order = np.argsort(sweep_values, kind="stable")
        s = slice(*crop) if crop is not None else slice(None)
        return cls(y=y[order][..., s], raw=raw[order][..., s], time=time[s], sweep_values=np.asarray(sweep_values)[order],
                   channels=list(channels), parameters=parameters or {}, sweep_key=sweep_key)

    @classmethod
    def from_sqlite(cls, path, channels="all", crop=None, bandpass=True, acquisition=None):
        """
        Load a sweep experiment directly from its SQLite file.

        Uses ``AcousticSQlite`` and parses ``sweepParams`` itself, so it does not
        depend on ``AcousticsSweepDatabase`` (not fully implemented yet).

        Parameters
        ----------
        path : str
            SQLite file.
        channels : 'all' or list[str]
            Waveform columns to load.
        crop : tuple[int, int], optional
            Sample range kept (after filtering the full record).
        bandpass : bool, optional
            Apply the preprocessing bandpass. Default True.
        acquisition : AcquisitionConfig, optional
            Filter settings. Default from the file's parameters.

        Returns
        -------
        SweepData
        """
        from ..data.sqlite_datasets import AcousticSQlite

        db = AcousticSQlite(path)
        try:
            params = dict(db.parameters)
            channels = db.waveform_columns if channels == "all" else list(channels)
            n_rows = len(db)
            raw = np.stack([np.stack(db.fetch_waveform_batch(c, range(n_rows))) for c in channels], axis=1)
            time = np.asarray(db.fetch_time(0), dtype=float) * 1e-9  # stored in ns
        finally:
            db.close()
        key, values = parse_sweep_parameters(params)
        if key == "transducerFrequency": values = values * 1e6
        if len(values) != n_rows: raise ValueError(f"{len(values)} sweep values for {n_rows} acquisitions")
        acquisition = AcquisitionConfig.from_sqlite_parameters(params) if acquisition is None else acquisition
        return cls.from_arrays(raw, time, values, channels, params, key, crop, bandpass, acquisition)

    def select(self, sweep_idx=None, channels=None):
        """
        Subset of sweep points and/or channels.

        Parameters
        ----------
        sweep_idx : array_like, optional
            Sweep point indices.
        channels : list[str], optional
            Channel names.

        Returns
        -------
        SweepData
        """
        b = slice(None) if sweep_idx is None else np.asarray(sweep_idx)
        c = slice(None) if channels is None else [self.channels.index(ch) for ch in channels]
        return SweepData(self.y[b][:, c], self.raw[b][:, c], self.time, self.sweep_values[b],
                         self.channels if channels is None else list(channels), self.parameters, self.sweep_key)


# -----------------------------------------------------------------------------
# Results
# -----------------------------------------------------------------------------

@dataclass
class FitResult:
    """
    Output of one fitting stage.

    Attributes
    ----------
    stage : str
        'A', 'B' or 'C'.
    material : pandas.DataFrame
        Fitted material values. Stage A: one row per (sweep point, layer); B/C: one row per layer.
    source : pandas.DataFrame
        Source parameters per (sweep point, direction).
    surrogate : dict
        Per fitted layer: ``sound_speed`` (c at f_ref), ``alpha0``, ``alpha_power``, ``f_ref``, ``density``, ``thickness``.
    loss : numpy.ndarray
        Normalized waveform loss per (sweep point, channel).
    history : list[dict]
        Loss per epoch.
    half_space : dict
        ``{direction: {'phase': phi_0 (rad), 'delay': tau_0 (s)}}`` of the input half-space.
    """
    stage: str
    material: pd.DataFrame
    source: pd.DataFrame
    surrogate: dict
    loss: np.ndarray
    history: list
    half_space: dict = field(default_factory=dict)

    def params_table(self):
        """Material parameters (stage A: one row per sweep point and layer)."""
        return self.material

    def source_table(self):
        """Source (Morlet) parameters per sweep point and direction."""
        return self.source

    def surrogate_curves(self, freqs=None, dispersion=True):
        """
        Frequency surrogate c(f) and alpha(f) for each fitted layer.

        Parameters
        ----------
        freqs : array_like, optional
            Frequencies in Hz. Default 0.5-5 MHz.
        dispersion : bool, optional
            Include Kramers-Kronig dispersion in c(f).

        Returns
        -------
        pandas.DataFrame
            Columns ``layer``, ``f``, ``sound_speed``, ``alpha``.
        """
        freqs = np.linspace(0.5e6, 5e6, 200) if freqs is None else np.asarray(freqs, dtype=float)
        rows = []
        for layer, s in self.surrogate.items():
            ratio = np.abs(freqs) / s["f_ref"]
            alpha = s["alpha0"] * ratio ** s["alpha_power"]
            inv_c = 1 / s["sound_speed"]
            if dispersion:
                g = kramers_kronig_term(torch.tensor(float(s["alpha_power"])), torch.tensor(ratio)).numpy()
                inv_c = inv_c + s["alpha0"] / (2 * math.pi * s["f_ref"]) * g
            rows.append(pd.DataFrame({"layer": layer, "f": freqs, "sound_speed": 1 / inv_c * np.ones_like(freqs),
                                      "alpha": alpha}))
        return pd.concat(rows, ignore_index=True)

    def save(self, path):
        """Save tables, surrogate and history as JSON."""
        out = {"stage": self.stage, "material": self.material.to_dict("list"), "source": self.source.to_dict("list"),
               "surrogate": {str(k): v for k, v in self.surrogate.items()}, "loss": self.loss.tolist(),
               "history": self.history, "half_space": self.half_space}
        with open(path, "w") as f: json.dump(out, f, default=float)

    @classmethod
    def load(cls, path):
        """Load a result saved with ``save``."""
        with open(path) as f: d = json.load(f)
        return cls(d["stage"], pd.DataFrame(d["material"]), pd.DataFrame(d["source"]),
                   {int(k): v for k, v in d["surrogate"].items()}, np.asarray(d["loss"]), d["history"],
                   d.get("half_space", {}))


# -----------------------------------------------------------------------------
# Fitter
# -----------------------------------------------------------------------------

SOURCE_KEYS = ("amplitude", "f_c", "sigma", "t0")

# Initial Adam step per iteration in physical units (decays with the cosine schedule), see TMMFitter.param_groups.
MATERIAL_STEPS = {
    "sound_speed": lambda v: 3e-3 * v,          # 0.3 %
    "density": lambda v: 5e-3 * v,              # 0.5 %
    "thickness": lambda v: 2e-3 * v,            # 0.2 %
    "alpha0": lambda v: max(1e-2 * v, 1.0),     # 1 % or 1 Np/m
    "alpha_power": lambda v: 1e-2,
}
SOURCE_STEPS = {"amplitude": 2e-3,   # fraction of the amplitude upper bound
                "f_c": 1e4, "sigma": 3e-9, "t0": 1e-9, "phase": 2e-2, "log_gain": 1e-2}


class TMMFitter:
    """
    Fit layer properties of a ``TransferMatrixModel`` to ``SweepData``.

    Parameters
    ----------
    model : TransferMatrixModel
        Initial stack. Its signal config is replaced to match the data time axis.
    data : SweepData
        Measured sweep.
    fit_layers : list[int]
        Layers to fit (typically one or two at a time). Other layers are frozen.
    fit_params : dict[int, dict[str, FitParam]], optional
        Per-layer overrides of ``default_fit_params``.
    tie : dict[int, int], optional
        ``{layer: owner}``: ``layer`` uses the fitted values of ``owner`` (e.g. two
        identical wear plates ``{3: 1}``).
    channel_weights : dict[str, float], optional
        Loss weight per channel name. Default 1 for all.
    fit_window : dict[str, tuple[float, float]], optional
        Time window (s) per channel name that enters the loss.
    echo_start : 'auto', float or None
        Start of the fitted echo (s). 'auto' masks the electrical main bang (see
        ``_main_bang_end``) plus ``guard``.
    guard : float
        Time (s) masked around saturated samples and after the main bang. Default 0.3 us.
    main_bang_search : float
        Window (s) at the start of the echo record searched for the main bang. Default 5 us.
    smooth_weight : float
        Weight of the second-difference smoothness penalty on the sources across
        the sweep (and on stage A material values). Default 1e-2.
    device, dtype : optional
        Override the model's device / dtype.
    pad_after : int, optional
        Zero padding for the FFT. Default the record length.
    progress : bool, optional
        Show progress bars. Default True.
    fit_half_space_phase : bool, optional
        Fit the constant phase phi_0 of the input half-space (one per direction). Default True.
    fit_half_space_delay : bool, optional
        Also fit its delay tau_0 (frequency-linear phase). Default False: a delay is
        nearly degenerate with the source t0 unless the echo carries signal.
    max_half_space_delay : float, optional
        Bound |tau_0| (s). Default 0.5 us.
    fit_source : bool or set[str], optional
        Source (Morlet) parameters to fit: True (all of ``amplitude, f_c, sigma, t0, phase``),
        False (none: keep the matched-filter initialization), or a subset. Default True.
    fit_echo_gain : bool, optional
        Fit the echo / transmission gain. Default True.
    """

    def __init__(self, model, data, fit_layers, fit_params=None, tie=None, channel_weights=None, fit_window=None,
                 echo_start="auto", guard=0.3e-6, main_bang_search=5e-6, smooth_weight=1e-2,
                 device=None, dtype=None, pad_after=None, progress=True,
                 fit_half_space_phase=True, fit_half_space_delay=False, max_half_space_delay=0.5e-6,
                 fit_source=True, fit_echo_gain=True):
        self.progress = progress
        self.model = model.to(device or model.device, dtype or model.dtype)
        self.data = data
        self.model.signal = SignalConfig(dt=data.dt, n_samples=data.n, t_start=float(data.time[0]),
                                         pad_after=data.n if pad_after is None else pad_after)
        self.model.invalidate_cache(); self.model._cache.clear()
        self.device, self.dtype = self.model.device, self.model.dtype

        self.tie = dict(tie or {})
        self.fit_layers = sorted(set(fit_layers) | set(self.tie))
        self.owners = sorted({self.tie.get(l, l) for l in self.fit_layers})
        self.fit_params = {l: default_fit_params(self.model.layers[l]) for l in self.owners}
        for l, overrides in (fit_params or {}).items(): self.fit_params[self.tie.get(l, l)].update(overrides)

        self.smooth_weight = smooth_weight
        all_source = set(SOURCE_KEYS) | {"phase"}
        self.fit_source = all_source if fit_source is True else set() if fit_source is False else set(fit_source)
        if self.fit_source - all_source: raise ValueError(f"unknown source keys {self.fit_source - all_source}")
        self.fit_echo_gain = fit_echo_gain
        self.channel_kinds = [_channel_info(c) for c in data.channels]
        self.directions = sorted({d for _, d in self.channel_kinds})
        weights = channel_weights or {}
        self.channel_weights = self.model.as_tensor([weights.get(c, 1.0) for c in data.channels])

        self.y = self.model.as_tensor(data.y)
        self.mask = self._build_mask(fit_window or {}, echo_start, guard, main_bang_search)
        self.denominator = (self.mask * self.y ** 2).sum(-1).clamp_min(1e-12)
        self.results = {}
        self._setup_half_space(fit_half_space_phase, fit_half_space_delay, max_half_space_delay)
        self._setup_material(per_frequency=False)
        self._init_sources()

    def _setup_half_space(self, fit_phase, fit_delay, max_delay):
        """Half-space phase phi_0 and delay tau_0 per direction, initialized from the model."""
        sides = [["forward", "reverse"][d] for d in self.directions]
        phase = self.model.as_tensor([self.model.half_space_phase[s] for s in sides])
        delay = self.model.as_tensor([self.model.half_space_delay[s] for s in sides])
        self.half_space_delay_bounds = (-max_delay, max_delay)
        self._hs_phase = torch.nn.Parameter(phase) if fit_phase else phase
        self._hs_delay_u = self._inverse(delay, *self.half_space_delay_bounds)
        if fit_delay: self._hs_delay_u = torch.nn.Parameter(self._hs_delay_u)
        self.fit_half_space = {"phase": fit_phase, "delay": fit_delay}

    def half_space(self):
        """Half-space phase (rad) and delay (s), each of shape (D,)."""
        return self._hs_phase, self._bounded(self._hs_delay_u, *self.half_space_delay_bounds)

    # -------------------------------------------------------------------------
    # Masks and initialization
    # -------------------------------------------------------------------------

    def _build_mask(self, fit_window, echo_start, guard, main_bang_search):
        """Boolean loss mask (B, C, N): fit window, no saturation (+ guard), no echo main bang."""
        t = self.data.time
        sat = self.model.to_numpy(self.model.saturation_mask(self.data.raw))
        g = max(int(round(guard / self.data.dt)), 0)
        if g: sat = maximum_filter1d(sat.astype(np.uint8), size=2 * g + 1, axis=-1).astype(bool)
        mask = ~sat
        self.echo_start = np.full((self.data.n_sweep, len(self.data.channels)), np.nan)
        for c, (name, (kind, _)) in enumerate(zip(self.data.channels, self.channel_kinds)):
            if name in fit_window:
                lo, hi = fit_window[name]
                mask[:, c] &= ((t >= lo) & (t <= hi))[None]
            if kind == "echo" and echo_start is not None:
                for b in range(self.data.n_sweep):
                    start = echo_start if not isinstance(echo_start, str) else self._main_bang_end(
                        self.data.raw[b, c], self.data.y[b, c], main_bang_search) + guard
                    self.echo_start[b, c] = start
                    mask[b, c] &= t >= start
        return self.model.as_tensor(mask)

    def _main_bang_end(self, raw, y, search, step_window=50e-9, step_fraction=0.2):
        """
        End time (s) of the electrical main bang in an echo record.

        The pulser drive and switching edges jump by hundreds of mV within tens of ns,
        while acoustic signals at a few MHz change by a few mV per sample. The main
        bang is taken to end at the last jump larger than ``step_fraction * clip_level``
        within ``step_window``, searching the first ``search`` seconds. Falls back to
        the decay of the bandpassed envelope below 10 % of its peak.

        Parameters
        ----------
        raw, y : numpy.ndarray
            Raw and bandpassed echo waveform (N,).
        search : float
            Search window from the start of the record (s).
        step_window : float
            Time over which a jump is measured (s). Default 50 ns.
        step_fraction : float
            Jump threshold as a fraction of the clip level (or of max |raw| without one).

        Returns
        -------
        float
            End of the main bang (s).
        """
        return main_bang_end(raw, y, self.data.time, self.model.acquisition.clip_level, search, step_window, step_fraction)

    def _init_sources(self, f_c_factors=(0.7, 0.85, 1.0, 1.15, 1.3), sigmas=(0.2e-6, 0.3e-6, 0.45e-6, 0.65e-6, 0.9e-6)):
        """
        Data-driven source initialization by matched filtering.

        For a Morlet source the model output is linear in A exp(i phase):
        y_hat = p s_cos(t - tau) + q s_sin(t - tau) with p = A cos(phase), q = -A sin(phase),
        where s_cos / s_sin are the responses to the phase 0 / -pi/2 pulses. For every
        (f_c, sigma) on a small grid, cross-correlation gives the best delay tau
        (-> t0), p and q in closed form; the grid point with the highest matched
        energy is kept per sweep point and direction.

        Parameters
        ----------
        f_c_factors : tuple[float]
            Multiples of the measured spectral centroid tried for f_c.
        sigmas : tuple[float]
            Gaussian widths (s) tried.
        """
        B, D, N = self.data.n_sweep, len(self.directions), self.data.n
        m = self.model
        y_masked = m.to_numpy(self.y * self.mask)
        f = np.fft.rfftfreq(N, self.data.dt)
        band = (f >= 0.25e6) & (f <= 20e6)
        P = np.abs(np.fft.rfft(y_masked, axis=-1)) ** 2 * band
        centroid = (P * f).sum(-1) / np.maximum(P.sum(-1), 1e-30)                         # (B, C)

        t_lo, t_hi = float(self.data.time[0]) - 3e-6, float(self.data.time[-1])
        self.source_bounds = {"amplitude": (0.0, 2.0), "f_c": (0.1e6, 15e6), "sigma": (0.03e-6, 5e-6), "t0": (t_lo, t_hi)}
        best = {k: np.zeros((B, D)) for k in ("score", "f_c", "sigma", "t0", "amplitude", "phase")}
        best["score"][:] = -np.inf

        n_fft = 2 * N
        Y = torch.fft.rfft(self.y * self.mask * self.channel_weights[:, None], n=n_fft)      # (B, C, F2)
        props = self.material_props()
        t_ref = float(self.data.time[0])
        with torch.no_grad():
            for j, d in enumerate(self.directions):
                chans = [c for c, (_, dd) in enumerate(self.channel_kinds) if dd == d]
                # transmission channels only when available: echo gain is unknown and echoes carry electrical residue
                trans = [c for c in chans if self.channel_kinds[c][0] == "transmission"]
                chans = trans or chans
                f_mean = centroid[:, chans].mean(-1)                                         # (B,)
                for fac in f_c_factors:
                    fc = m.as_tensor(np.clip(f_mean * fac, 0.2e6, 10e6))
                    for sg in sigmas:
                        t_pulse = t_ref + 4 * sg                                              # pulse fully inside the record
                        resp = []
                        for ph in (0.0, -math.pi / 2):
                            x = m.morlet_pulse(fc, sg, t_pulse, 1.0, ph)                       # (B, N)
                            X = torch.fft.rfft(m.pad_signal(x), n=m.signal.n_total)
                            hs_phase, hs_delay = self.half_space()
                            H = m.responses(props, reverse=bool(d), half_space_phase=hs_phase[j], half_space_delay=hs_delay[j])
                            H_bp = m.bandpass_response.to(m.cdtype)
                            sim = [m.unpad_signal(torch.fft.irfft(X * (H[0] if self.channel_kinds[c][0] == "transmission" else H[1]) * H_bp,
                                                                  n=m.signal.n_total)) for c in chans]
                            resp.append(torch.stack(sim, 1) * self.channel_weights[chans][:, None])  # (B, Cd, N)
                        energy = sum((r ** 2).sum((-1, -2)) for r in resp) / 2                 # (B,)
                        corr = [torch.fft.irfft((Y[:, chans] * torch.conj(torch.fft.rfft(r, n=n_fft))).sum(1), n=n_fft)
                                for r in resp]                                                # (B, 2N): lag k at index k mod 2N
                        score = (corr[0] ** 2 + corr[1] ** 2) / energy[:, None].clamp_min(1e-30)
                        lags = torch.fft.fftfreq(n_fft, 1 / n_fft, device=self.device)       # integer lags
                        t0_all = t_pulse + lags * self.data.dt
                        valid = (t0_all >= t_lo) & (t0_all <= t_hi)
                        score = torch.where(valid[None], score, torch.full_like(score, -1.0))
                        k = score.argmax(-1)                                                  # (B,)
                        sc = m.to_numpy(score.gather(-1, k[:, None])[:, 0])
                        better = sc > best["score"][:, j]
                        p_ = m.to_numpy(corr[0].gather(-1, k[:, None])[:, 0] / energy)
                        q_ = m.to_numpy(corr[1].gather(-1, k[:, None])[:, 0] / energy)
                        vals = {"score": sc, "f_c": m.to_numpy(fc), "sigma": np.full(B, sg), "t0": m.to_numpy(t0_all[k]),
                                "amplitude": np.hypot(p_, q_), "phase": np.arctan2(-q_, p_)}
                        for key, v in vals.items(): best[key][:, j] = np.where(better, v, best[key][:, j])

        amp_hi = float(best["amplitude"].max()) * 4 + 1e-6
        self.source_bounds["amplitude"] = (0.0, amp_hi)
        maybe = lambda x, fit: torch.nn.Parameter(x) if fit else x
        self._source_u = {k: maybe(self._inverse(m.as_tensor(best[k]), *self.source_bounds[k]), k in self.fit_source)
                          for k in SOURCE_KEYS}
        self._phase = maybe(m.as_tensor(best["phase"]), "phase" in self.fit_source)
        self._log_gain = maybe(torch.zeros(1, dtype=self.dtype, device=self.device), self.fit_echo_gain)  # echo / transmission gain
        self.init_score = best["score"]

    # -------------------------------------------------------------------------
    # Parametrization
    # -------------------------------------------------------------------------

    @staticmethod
    def _bounded(u, lower, upper):
        """lower + (upper - lower) * (tanh(u) / 2 + 0.5), as in ``morlet_fitter.py``."""
        return lower + (upper - lower) * (torch.tanh(u) / 2 + 0.5)

    @staticmethod
    def _inverse(value, lower, upper):
        """Inverse of ``_bounded`` (values clipped just inside the bounds)."""
        s = ((value - lower) / (upper - lower)).clamp(1e-4, 1 - 1e-4)
        return torch.atanh(2 * s - 1)

    def _setup_material(self, per_frequency, values=None, fit_power=None):
        """
        Create the raw material parameters.

        Parameters
        ----------
        per_frequency : bool
            One value per sweep point (stage A) or shared (stage C).
        values : dict[(int, str), array_like], optional
            Initial values; default the ``FitParam`` values.
        fit_power : bool, optional
            Override ``FitParam.fit`` for ``alpha_power``.
        """
        self.per_frequency = per_frequency
        n = self.data.n_sweep if per_frequency else 1
        self._material_u = {}
        for l in self.owners:
            for key, p in self.fit_params[l].items():
                fit = p.fit if not (key == "alpha_power" and fit_power is not None) else fit_power
                if per_frequency and key == "alpha_power": fit = False   # alpha constant within a pulse in stage A
                if not fit: continue
                v = values.get((l, key), p.value) if values else p.value
                v = self.model.as_tensor(np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy())
                self._material_u[(l, key)] = torch.nn.Parameter(self._inverse(v, p.lower, p.upper))

    def material_props(self):
        """
        Layer properties for the forward model.

        Returns
        -------
        dict[str, torch.Tensor]
            Each of shape (B or 1, L).
        """
        base = self.model.layer_tensors()
        n = self.data.n_sweep if self.per_frequency else 1
        props = {}
        for key, values in base.items():
            cols = []
            for l in range(len(self.model.layers)):
                owner = self.tie.get(l, l)
                if (owner, key) in self._material_u:
                    p = self.fit_params[owner][key]
                    cols.append(self._bounded(self._material_u[(owner, key)], p.lower, p.upper).expand(n))
                elif self.per_frequency and key == "alpha_power" and owner in self.owners:
                    cols.append(torch.zeros(n, dtype=self.dtype, device=self.device))
                else:
                    cols.append(values[l].expand(n))
            props[key] = torch.stack(cols, -1)
        return props

    def sources(self):
        """Source parameters, each (B, D), plus phase."""
        src = {k: self._bounded(u, *self.source_bounds[k]) for k, u in self._source_u.items()}
        src["phase"] = self._phase
        return src

    def parameters(self):
        """All trainable tensors."""
        hs = [p for p, fit in ((self._hs_phase, self.fit_half_space["phase"]), (self._hs_delay_u, self.fit_half_space["delay"])) if fit]
        params = list(self._material_u.values()) + list(self._source_u.values()) + [self._phase, self._log_gain] + hs
        return [p for p in params if p.requires_grad]

    def param_groups(self, lr_scale=1.0):
        """
        Adam parameter groups with learning rates set from physical step sizes.

        Adam moves every raw parameter by about ``lr`` per step, regardless of the
        gradient size. With the tanh reparametrization, a raw step ``du`` changes
        the value by about ``(upper - lower) / 2 * du``, so ``lr = step / ((upper - lower) / 2)``
        gives the physical step in ``MATERIAL_STEPS`` / ``SOURCE_STEPS``.

        Parameters
        ----------
        lr_scale : float
            Multiplier for all learning rates.

        Returns
        -------
        list[dict]
        """
        groups = []
        for (l, key), u in self._material_u.items():
            p = self.fit_params[l][key]
            step = MATERIAL_STEPS[key](abs(p.value))
            groups.append({"params": [u], "lr": lr_scale * step / ((p.upper - p.lower) / 2)})
        for key, u in self._source_u.items():
            if not u.requires_grad: continue
            lo, hi = self.source_bounds[key]
            step = SOURCE_STEPS[key] if key != "amplitude" else SOURCE_STEPS[key] * hi
            groups.append({"params": [u], "lr": lr_scale * step / ((hi - lo) / 2)})
        if self._phase.requires_grad: groups.append({"params": [self._phase], "lr": lr_scale * SOURCE_STEPS["phase"]})
        if self._log_gain.requires_grad: groups.append({"params": [self._log_gain], "lr": lr_scale * SOURCE_STEPS["log_gain"]})
        if self.fit_half_space["phase"]:
            groups.append({"params": [self._hs_phase], "lr": lr_scale * SOURCE_STEPS["phase"]})
        if self.fit_half_space["delay"]:
            groups.append({"params": [self._hs_delay_u], "lr": lr_scale * SOURCE_STEPS["t0"] / self.half_space_delay_bounds[1]})
        return groups

    # -------------------------------------------------------------------------
    # Forward model and loss
    # -------------------------------------------------------------------------

    def forward(self, props=None, unit_amplitude=False, bandpass=True):
        """
        Simulated waveforms for all sweep points and channels.

        Parameters
        ----------
        props : dict[str, torch.Tensor], optional
            Layer properties; default ``material_props()``.
        unit_amplitude : bool, optional
            Use amplitude 1 for every source (used in initialization).
        bandpass : bool, optional
            Apply the preprocessing bandpass (to compare with ``data.y``).

        Returns
        -------
        torch.Tensor
            Shape (B, C, N), before the voltage cutoff.
        """
        m = self.model
        props = self.material_props() if props is None else props
        src = self.sources()
        amp = torch.ones_like(src["f_c"]) if unit_amplitude else src["amplitude"]
        x = m.morlet_pulse(src["f_c"], src["sigma"], src["t0"], amp, src["phase"])          # (B, D, N)
        X = torch.fft.rfft(m.pad_signal(x), n=m.signal.n_total)                               # (B, D, F)
        H_bp = m.bandpass_response.to(m.cdtype) if bandpass else 1.0
        hs_phase, hs_delay = self.half_space()
        H = {d: m.responses(props, reverse=bool(d), half_space_phase=hs_phase[j], half_space_delay=hs_delay[j])
             for j, d in enumerate(self.directions)}                                           # (B|1, F) each
        out = []
        for name, (kind, d) in zip(self.data.channels, self.channel_kinds):
            Hc = H[d][0] if kind == "transmission" else H[d][1] * torch.exp(self._log_gain).to(m.cdtype)
            out.append(X[:, self.directions.index(d)] * Hc * H_bp)
        y = torch.fft.irfft(torch.stack(out, 1), n=m.signal.n_total)
        return m.unpad_signal(y)

    def predict(self, bandpass=True, cutoff=False):
        """
        Fitted waveforms as NumPy (B, C, N).

        Parameters
        ----------
        bandpass : bool, optional
            Apply the preprocessing bandpass (compare with ``data.y``). Default True.
        cutoff : bool, optional
            Clip at the oscilloscope range, i.e. what the scope would record
            (use with ``bandpass=False`` to compare with ``data.raw``). Default False.
        """
        with torch.no_grad():
            y = self.forward(bandpass=bandpass)
            if cutoff: y = self.model.voltage_cutoff(y)
        return self.model.to_numpy(y)

    @staticmethod
    def _second_difference(x):
        """Mean squared second difference along the sweep axis (dim 0)."""
        if x.shape[0] < 3: return x.new_zeros(())
        return ((x[2:] - 2 * x[1:-1] + x[:-2]) ** 2).mean()

    def loss_terms(self, envelope_weight=0.0):
        """
        Loss components.

        Parameters
        ----------
        envelope_weight : float
            Weight of the envelope (Hilbert) loss relative to the waveform loss;
            ``inf`` uses the envelope loss only. Helps avoid cycle skipping early on.

        Returns
        -------
        dict[str, torch.Tensor]
            ``total``, ``waveform`` (B, C), ``envelope`` and ``smooth``.
        """
        sim = self.forward()
        wave = (self.mask * (sim - self.y) ** 2).sum(-1) / self.denominator                  # (B, C)
        total = 0.0
        terms = {"waveform": wave}
        if envelope_weight:
            env_s, env_y = self.model.envelope(sim), self._envelope_y()
            env = (self.mask * (env_s - env_y) ** 2).sum(-1) / self.denominator
            terms["envelope"] = env
            total = total + (env * self.channel_weights).sum(-1).mean() * (1.0 if math.isinf(envelope_weight) else envelope_weight)
        if not math.isinf(envelope_weight):
            total = total + (wave * self.channel_weights).sum(-1).mean()

        src = self.sources()
        smooth = sum(self._second_difference(self._normalized(src[k], *self.source_bounds[k])) for k in SOURCE_KEYS)
        smooth = smooth + self._second_difference(torch.cos(src["phase"])) + self._second_difference(torch.sin(src["phase"]))
        if self.per_frequency:
            for (l, key), u in self._material_u.items():
                p = self.fit_params[l][key]
                smooth = smooth + self._second_difference(self._normalized(self._bounded(u, p.lower, p.upper), p.lower, p.upper))
        terms["smooth"] = smooth
        terms["total"] = total + self.smooth_weight * smooth * self.data.n_sweep
        return terms

    @staticmethod
    def _normalized(x, lower, upper):
        return (x - lower) / (upper - lower)

    def _envelope_y(self):
        if not hasattr(self, "_env_y"): self._env_y = self.model.envelope(self.y)
        return self._env_y

    # -------------------------------------------------------------------------
    # Optimization
    # -------------------------------------------------------------------------

    def _optimize(self, epochs, lr_scale, envelope_fraction, lbfgs_steps, desc):
        """Adam (physical step sizes, cosine schedule; envelope loss for the first ``envelope_fraction``) + optional L-BFGS."""
        params = self.parameters()
        opt = torch.optim.Adam(self.param_groups(lr_scale))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1), eta_min=0)
        history = []
        n_env = int(envelope_fraction * epochs)
        for epoch in (bar := tqdm(range(epochs), desc=desc, disable=not self.progress, mininterval=1.0)):
            opt.zero_grad()
            terms = self.loss_terms(envelope_weight=math.inf if epoch < n_env else 0.0)
            terms["total"].backward()
            opt.step(); sched.step()
            rec = {"epoch": epoch, "total": terms["total"].item(), "waveform": terms["waveform"].mean().item(),
                   "smooth": float(terms["smooth"].detach()), "envelope_phase": epoch < n_env}
            history.append(rec)
            if epoch % 20 == 0: bar.set_postfix(loss=f"{rec['total']:.4f}", wave=f"{rec['waveform']:.4f}")
        if lbfgs_steps:
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_steps, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                total = self.loss_terms()["total"]
                total.backward()
                return total
            opt.step(closure)
            with torch.no_grad(): terms = self.loss_terms()
            history.append({"epoch": epochs, "total": terms["total"].item(), "waveform": terms["waveform"].mean().item(),
                            "smooth": float(terms["smooth"]), "envelope_phase": False, "lbfgs": True})
        return history

    def _snapshot(self, stage, history):
        """Collect the current parameters into a ``FitResult``."""
        with torch.no_grad():
            props = {k: self.model.to_numpy(v) for k, v in self.material_props().items()}
            src = {k: self.model.to_numpy(v) for k, v in self.sources().items()}
            wave = self.model.to_numpy(self.loss_terms()["waveform"])
        rows = []
        for l in self.owners:
            for b in range(props["sound_speed"].shape[0]):
                row = {"layer": l, "name": self.model.layers[l].name}
                if self.per_frequency: row.update(sweep_value=self.data.sweep_values[b], f_c=src["f_c"][b].mean())
                row.update({k: props[k][b, l] for k in MATERIAL_FIT_KEYS + ("f_ref",)})
                row["Z"] = row["density"] * row["sound_speed"]
                row["fitted"] = [k for (ll, k) in self._material_u if ll == l]
                rows.append(row)
        source = pd.DataFrame([{"sweep_value": self.data.sweep_values[b], "direction": ["forward", "reverse"][d],
                                **{k: src[k][b, j] for k in SOURCE_KEYS + ("phase",)}}
                               for b in range(self.data.n_sweep) for j, d in enumerate(self.directions)])
        surrogate = {} if self.per_frequency else {
            l: {k: float(props[k][0, l]) for k in MATERIAL_FIT_KEYS + ("f_ref",)} for l in self.owners}
        with torch.no_grad(): hs_phase, hs_delay = (self.model.to_numpy(v) for v in self.half_space())
        half_space = {["forward", "reverse"][d]: {"phase": float(np.angle(np.exp(1j * hs_phase[j]))), "delay": float(hs_delay[j])}
                      for j, d in enumerate(self.directions)}
        return FitResult(stage, pd.DataFrame(rows), source, surrogate, wave, history, half_space)

    def stage_a_per_frequency(self, epochs=500, lr_scale=1.0, envelope_fraction=0.0, lbfgs_steps=0):
        """
        Stage A: independent material values per sweep point (constant alpha and c within a pulse).

        Returns
        -------
        FitResult
        """
        self.model.dispersion = False
        self._setup_material(per_frequency=True)
        history = self._optimize(epochs, lr_scale, envelope_fraction, lbfgs_steps, "Stage A (per frequency)")
        self.results["A"] = self._snapshot("A", history)
        return self.results["A"]

    def stage_b_surrogate(self, min_relative_spread=0.1):
        """
        Stage B: summarize stage A into the power-law / Kramers-Kronig surrogate per layer.

        The exponent n is estimated from alpha(f_c) only when the fitted source
        centre frequencies spread by more than ``min_relative_spread`` (std / mean);
        otherwise the initial ``alpha_power`` is kept and n is left to stage C.

        Returns
        -------
        FitResult
        """
        res_a = self.results["A"]
        w_all = 1 / np.maximum(res_a.loss.mean(-1), 1e-6)
        values, surrogate = {}, {}
        for l in self.owners:
            df = res_a.material[res_a.material["layer"] == l]
            w = w_all / w_all.sum()
            f_c = df["f_c"].to_numpy()
            f_ref = float(_weighted_median(f_c, w))
            p_n = self.fit_params[l]["alpha_power"]
            alpha = df["alpha0"].to_numpy()
            spread = np.sqrt(np.cov(f_c, aweights=w)) / f_ref if len(f_c) > 1 else 0.0
            n = p_n.value
            ok = alpha > 1e-3
            if spread > min_relative_spread and ok.sum() > 3:
                A = np.stack([np.ones(ok.sum()), np.log(f_c[ok] / f_ref)], 1)
                coef = np.linalg.lstsq(A * np.sqrt(w[ok])[:, None], np.log(alpha[ok]) * np.sqrt(w[ok]), rcond=None)[0]
                if p_n.lower < coef[1] < p_n.upper: n = float(coef[1])  # a value at/over a bound is not trusted: keep the prior
            a0 = float(_weighted_median(alpha * (f_ref / f_c) ** n, w))
            g = self.model.to_numpy(kramers_kronig_term(torch.tensor(float(n)), torch.tensor(f_c / f_ref)))
            c0 = float(1 / _weighted_median(1 / df["sound_speed"].to_numpy() - a0 / (2 * np.pi * f_ref) * g, w))
            s = {"sound_speed": c0, "alpha0": a0, "alpha_power": n, "f_ref": f_ref,
                 "density": float(_weighted_median(df["density"].to_numpy(), w)),
                 "thickness": float(_weighted_median(df["thickness"].to_numpy(), w)), "f_c_spread": float(spread)}
            surrogate[l] = s
            for k in MATERIAL_FIT_KEYS:
                p = self.fit_params[l][k]
                values[(l, k)] = float(np.clip(s[k], p.lower, p.upper))
            for layer in [l] + [k for k, v in self.tie.items() if v == l]:
                self.model.update_layer(layer, f_ref=f_ref)
        self._stage_b_values = values
        mat = pd.DataFrame([{"layer": l, "name": self.model.layers[l].name, **s} for l, s in surrogate.items()])
        self.results["B"] = FitResult("B", mat, res_a.source, surrogate, res_a.loss, [], res_a.half_space)
        return self.results["B"]

    def stage_c_joint(self, epochs=1500, lr_scale=1.0, envelope_fraction=0.0, lbfgs_steps=0, fit_power=True, dispersion=True):
        """
        Stage C: shared material parameters with the frequency surrogate applied at every FFT bin.

        Parameters
        ----------
        fit_power : bool
            Fit the attenuation exponent n (from the in-band spectral shape).
        dispersion : bool
            Kramers-Kronig dispersion of the sound speed.

        Returns
        -------
        FitResult
        """
        self.model.dispersion = dispersion
        values = getattr(self, "_stage_b_values", None)
        if values:
            for l in self.owners: self.fit_params[l]["alpha_power"].value = values[(l, "alpha_power")]
        self._setup_material(per_frequency=False, values=values, fit_power=fit_power)
        history = self._optimize(epochs, lr_scale, envelope_fraction, lbfgs_steps, "Stage C (joint)")
        self.results["C"] = self._snapshot("C", history)
        return self.results["C"]

    def fit(self, stages=("A", "B", "C"), epochs=(500, 1500), lr_scale=(1.0, 1.0), lbfgs_steps=0, **kwargs):
        """
        Run the fitting stages.

        Parameters
        ----------
        stages : tuple[str]
            Any of 'A', 'B', 'C' in order.
        epochs : tuple[int, int]
            Adam epochs for stages A and C.
        lr_scale : tuple[float, float]
            Learning-rate multipliers for stages A and C (see ``param_groups``).
        lbfgs_steps : int
            L-BFGS iterations after each Adam stage (0 to skip).
        **kwargs
            Passed to ``stage_c_joint`` (``fit_power``, ``dispersion``).

        Returns
        -------
        FitResult
            Result of the last stage.
        """
        result = None
        if "A" in stages: result = self.stage_a_per_frequency(epochs[0], lr_scale[0], lbfgs_steps=lbfgs_steps)
        if "B" in stages: result = self.stage_b_surrogate()
        if "C" in stages: result = self.stage_c_joint(epochs[-1], lr_scale[-1], lbfgs_steps=lbfgs_steps, **kwargs)
        return result

    def apply_to_model(self, result=None):
        """
        Write a shared (stage B/C) result into ``model.layers`` (and the half-space
        phase into the model) so later fits start from it and treat these layers as known.

        Parameters
        ----------
        result : FitResult, optional
            Default the latest of C, B.
        """
        result = result or self.results.get("C") or self.results.get("B")
        for l, s in result.surrogate.items():
            changes = {k: s[k] for k in MATERIAL_FIT_KEYS + ("f_ref",)}
            for layer in [l] + [k for k, v in self.tie.items() if v == l]:
                self.model.update_layer(layer, **changes)
        for side, hs in result.half_space.items():
            self.model.half_space_phase[side], self.model.half_space_delay[side] = hs["phase"], hs["delay"]

    # -------------------------------------------------------------------------
    # Visualization
    # -------------------------------------------------------------------------

    def plot_history(self, ax=None):
        """Loss history of every stage that ran."""
        if ax is None: _, ax = plt.subplots(figsize=(8, 3))
        for stage, res in self.results.items():
            if res.history: ax.semilogy([h["total"] for h in res.history], label=f"stage {stage}")
        ax.set(xlabel="Epoch", ylabel="Loss", title="Loss history")
        ax.legend()
        return ax

    def plot_fits(self, sweep_values=None, channels=None, crop=None):
        """
        Measured (bandpassed) vs fitted waveforms; masked samples shaded.

        Parameters
        ----------
        sweep_values : list[float], optional
            Sweep values to show (nearest points). Default 3 spread over the sweep.
        channels : list[str], optional
            Channels to show. Default all.
        crop : tuple[float, float], optional
            Time range in s.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
        """
        sv = self.data.sweep_values
        idx = (np.linspace(0, len(sv) - 1, 3).astype(int) if sweep_values is None
               else [int(np.argmin(np.abs(sv - v))) for v in sweep_values])
        channels = self.data.channels if channels is None else channels
        pred, mask, t = self.predict(), self.model.to_numpy(self.mask), self.data.time * 1e6
        fig, ax = plt.subplots(len(idx), len(channels), figsize=(FIG_WIDTH, 2.4 * len(idx)), squeeze=False, sharex=True)
        for i, b in enumerate(idx):
            for j, name in enumerate(channels):
                c = self.data.channels.index(name)
                a = ax[i, j]
                a.plot(t, self.data.y[b, c], lw=0.8, label="measured")
                a.plot(t, pred[b, c], lw=0.8, label="TMM fit")
                a.fill_between(t, 0, 1, where=~mask[b, c].astype(bool), color="grey", alpha=0.15,
                               transform=a.get_xaxis_transform(), label="masked")
                lim = 1.3 * np.abs(self.data.y[b, c]).max()   # scale to the data, not to the (masked) main-bang prediction
                a.set_ylim(-lim, lim)
                a.set_title(f"{name.replace('voltage_', '')} | {self.data.sweep_key}={sv[b] / 1e6:.2f} MHz", fontsize=10)
                if crop is not None: a.set_xlim(crop[0] * 1e6, crop[1] * 1e6)
        ax[0, 0].legend(fontsize=8)
        for a in ax[-1]: a.set_xlabel("Time (μs)")
        for a in ax[:, 0]: a.set_ylabel("mV")
        fig.tight_layout()
        return fig, ax

    def plot_residual_map(self, channel=None, crop=None, ax=None):
        """
        Residual (measured - fit) over sweep value and time for one channel.

        Returns
        -------
        matplotlib.axes.Axes
        """
        channel = self.data.channels[0] if channel is None else channel
        c = self.data.channels.index(channel)
        res = (self.data.y[:, c] - self.predict()[:, c]) * self.model.to_numpy(self.mask)[:, c]
        if ax is None: _, ax = plt.subplots(figsize=(FIG_WIDTH / 2, 4))
        sv, t = self.data.sweep_values / 1e6, self.data.time * 1e6
        lim = np.abs(self.data.y[:, c]).max()
        im = ax.imshow(res, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                       extent=[t[0], t[-1], sv[0], sv[-1]])
        ax.figure.colorbar(im, ax=ax, label="Residual (mV)")
        ax.set(xlabel="Time (μs)", ylabel=f"{self.data.sweep_key} (MHz)", title=f"Residual: {channel}")
        if crop is not None: ax.set_xlim(crop[0] * 1e6, crop[1] * 1e6)
        return ax

    def plot_surrogate(self, freqs=None):
        """
        Frequency surrogate c(f) and alpha(f) per fitted layer, with stage A estimates.

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
        """
        res = self.results.get("C") or self.results.get("B")
        fig, ax = plt.subplots(1, 2, figsize=(FIG_WIDTH, 4))
        curves = res.surrogate_curves(freqs, dispersion=self.model.dispersion) if res else None
        for l in self.owners:
            label = f"{l}: {self.model.layers[l].name}"
            if curves is not None:
                cl = curves[curves.layer == l]
                ax[0].plot(cl.f / 1e6, cl.sound_speed, label=f"{label} surrogate")
                ax[1].plot(cl.f / 1e6, cl.alpha, label=f"{label} surrogate")
            if "A" in self.results:
                df = self.results["A"].material
                df = df[df.layer == l]
                ax[0].scatter(df.f_c / 1e6, df.sound_speed, s=8, alpha=0.6, label=f"{label} stage A")
                ax[1].scatter(df.f_c / 1e6, df.alpha0, s=8, alpha=0.6, label=f"{label} stage A")
        ax[0].set(xlabel="Frequency (MHz)", ylabel="Sound speed (m/s)", title="c(f)")
        ax[1].set(xlabel="Frequency (MHz)", ylabel="Attenuation (Np/m)", title="α(f)")
        ax[0].legend(fontsize=8)
        fig.tight_layout()
        return fig, ax

    def plot_sources(self):
        """Fitted source parameters across the sweep."""
        res = self.results.get("C") or self.results.get("A")
        fig, ax = plt.subplots(1, 4, figsize=(FIG_WIDTH, 3))
        scale = {"amplitude": 1, "f_c": 1e-6, "sigma": 1e6, "t0": 1e6}
        units = {"amplitude": "mV", "f_c": "MHz", "sigma": "μs", "t0": "μs"}
        for direction, df in res.source.groupby("direction"):
            for a, k in zip(ax, SOURCE_KEYS):
                a.plot(df.sweep_value / 1e6, df[k] * scale[k], ".", ms=3, label=direction)
                a.set(xlabel=f"{self.data.sweep_key} (MHz)", title=f"{k} ({units[k]})")
        ax[0].legend()
        fig.tight_layout()
        return fig, ax


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def main_bang_end(raw, y, time, clip_level, search, step_window=50e-9, step_fraction=0.2):
    """
    End time (s) of the electrical main bang in an echo record.

    The pulser drive and switching edges jump by hundreds of mV within tens of ns,
    while acoustic signals at a few MHz change by a few mV per sample. The main
    bang is taken to end at the last jump larger than ``step_fraction * clip_level``
    within ``step_window``, searching the first ``search`` seconds. Falls back to
    the decay of the bandpassed envelope below 10 % of its peak.

    Parameters
    ----------
    raw, y : numpy.ndarray
        Raw and bandpassed echo waveform (N,).
    time : numpy.ndarray
        Time axis (s), shape (N,).
    clip_level : float or None
        Oscilloscope clip level; None uses max |raw|.
    search : float
        Search window from the start of the record (s).
    step_window : float, optional
        Time over which a jump is measured (s). Default 50 ns.
    step_fraction : float, optional
        Jump threshold as a fraction of the clip level. Default 0.2.

    Returns
    -------
    float
        End of the main bang (s).
    """
    t = np.asarray(time)
    k = max(int(round(step_window / (t[1] - t[0]))), 1)
    level = clip_level or np.abs(raw).max()
    jumps = np.abs(raw[k:] - raw[:-k]) > step_fraction * level
    jumps &= t[k:] <= t[0] + search
    if jumps.any(): return t[np.flatnonzero(jumps)[-1] + k]
    env = np.abs(sp_signal.hilbert(y))
    peak = np.argmax(env * (t <= t[0] + search))
    below = np.flatnonzero(env[peak:] < 0.1 * env[peak])
    return t[peak + below[0]] if len(below) else t[peak]


def _weighted_median(x, w):
    """Weighted median of ``x``."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return x[order][np.searchsorted(cw, 0.5 * cw[-1])]
