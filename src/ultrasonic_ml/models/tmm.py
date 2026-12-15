"""
Normal-incidence acoustic transfer matrix model (TMM) in PyTorch.

Class version of ``tmm_np.py``. The math is written in torch so the same code
runs on CPU or GPU (``device='cpu' | 'cuda'``) and is differentiable, which
``tmm_fitter.py`` uses to fit layer properties.

Theory and notation follow ``Notebooks/toy_tmm_modeling/summary.md``:

    [psi_ir, psi_il]^T = P_0 D_01 P_1 D_12 ... P_{L-1} [psi_fr, 0]^T = T [psi_fr, 0]^T

    transmission  H_t = 1 / T_00         reflection  H_r = T_10 / T_00

Differences from ``tmm_np.py``
------------------------------
* Sign of the attenuation: the propagation matrix is
  ``P = diag(exp((i k + alpha) d), exp(-(i k + alpha) d))``. With the NumPy FFT
  convention (``exp(-i 2 pi f t)`` forward kernel) and ``psi_i = T psi_f``, this
  makes a positive alpha attenuate. ``tmm_np.py`` used ``(i k - alpha)``, so a
  positive attenuation amplified the transmitted wave.
* Attenuation can follow a power law ``alpha(f) = alpha0 (|f| / f_ref)^n``
  (``n = 0`` reproduces ``tmm_np.py``), with optional Kramers-Kronig dispersion
  of the sound speed (``dispersion=True``).
* The transfer matrix is evaluated for all frequencies at once and cached; the
  2 x 2 products are written out element-wise.
* ``rfft`` / ``irfft`` are used, so the output waveforms are real by construction.
* Layer properties may carry leading batch dimensions (e.g. one stack per sweep point).
* Half-space phase: the input medium is usually a half-space (transducer), whose
  reference plane is unknown. A phase matrix Phi = diag(exp(i theta), exp(-i theta)),
  theta(f) = phi_0 + 2 pi f tau_0, is put in front of the stack (T -> Phi T), so
  H_t -> exp(-i theta) H_t and H_r -> exp(-2 i theta) H_r. ``half_space_phase`` /
  ``half_space_delay`` hold (phi_0, tau_0) per direction; ``TMMFitter`` fits them.
* Defect surrogates (``tmm_elements.py``): interface elements between layers replace
  the perfect-bond matrix D (``set_interface``), and damage models change one layer's
  properties (``set_damage``). Their parameters can be overridden per call with an
  ``elements`` dict, e.g. ``{'interface3.compliance': tensor}``.
"""

import math

import numpy as np
import pandas as pd
import torch
import matplotlib
import matplotlib.pyplot as plt
from scipy import signal as sp_signal

from .tmm_config import Material, SignalConfig, AcquisitionConfig, material_table, MATERIAL_FIT_KEYS
from .tmm_elements import InterfaceElement, EffectiveMedium, state_to_wave

FIG_WIDTH = 14  # default figure width (in). Fixed so importing never needs a display.

_DTYPES = {"float32": torch.float32, "float64": torch.float64,
           torch.float32: torch.float32, torch.float64: torch.float64}
_COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}


def kramers_kronig_term(alpha_power, f_ratio):
    """
    Frequency dependent part of the Kramers-Kronig dispersion for a power-law attenuation.

    For alpha(w) = alpha0 |w / w_ref|^n (0 < n < 3) the causal phase velocity is
    (Szabo, J. Acoust. Soc. Am. 96, 491, 1994)

        1/c(f) = 1/c(f_ref) + alpha0 / (2 pi f_ref) * g(n, f / f_ref)
        g(n, x) = tan(n pi / 2) (x^(n-1) - 1)       -> -(2/pi) ln(x) for n = 1

    ``g`` is evaluated as -(expm1(e ln x) / e) * (e / tan(e pi / 2)) with e = n - 1,
    which is finite at n = 1.

    Parameters
    ----------
    alpha_power : torch.Tensor
        Exponent n.
    f_ratio : torch.Tensor
        |f| / f_ref (strictly positive).

    Returns
    -------
    torch.Tensor
        g(n, f / f_ref).
    """
    eps = alpha_power - 1.0
    eps = torch.where(eps.abs() < 1e-6, torch.full_like(eps, 1e-6), eps)
    log_x = torch.log(f_ratio)
    return -(torch.expm1(eps * log_x) / eps) * (eps / torch.tan(eps * math.pi / 2))


class TransferMatrixModel:
    """
    Transfer matrix model of a layered stack, with signal generation,
    preprocessing (bandpass, voltage cutoff), acoustic path bookkeeping and
    basic visualization.

    Parameters
    ----------
    layers : list[Material] or pandas.DataFrame or list[dict]
        Layers ordered from input to output. DataFrames and dicts use the
        ``tmm_np.py`` columns (``density``, ``sound_speed``, ``thickness``,
        ``attenuation``, ``name``, ``name_mpl``).
    signal : SignalConfig, optional
        Time axis and default input pulse.
    acquisition : AcquisitionConfig, optional
        Oscilloscope range and bandpass filter settings.
    device : str or torch.device, optional
        ``'cpu'`` or ``'cuda'``. Default ``'cpu'``.
    dtype : str or torch.dtype, optional
        ``'float64'`` (default) or ``'float32'``. Consumer GPUs run float64 at a
        small fraction of float32 speed, so prefer float32 on GPU.
    dispersion : bool, optional
        Apply Kramers-Kronig dispersion consistent with the attenuation power law.
        Default False (constant sound speed, as in ``tmm_np.py``).
    half_space_phase : float or tuple[float, float], optional
        Constant phase phi_0 (rad) of the input half-space, for the forward and
        reverse directions (a scalar applies to both). Default 0.
    half_space_delay : float or tuple[float, float], optional
        Delay tau_0 (s) of the input half-space reference plane. Default 0.
    interfaces : dict[int, InterfaceElement], optional
        Defect elements at interfaces: key ``l`` is the interface between layer
        ``l - 1`` and layer ``l`` (1 <= l <= L - 1). Default: perfect bonds.
    damage : dict[int, EffectiveMedium], optional
        Damage models per layer. Default none.
    """

    def __init__(self, layers, signal=None, acquisition=None, device="cpu", dtype="float64", dispersion=False,
                 half_space_phase=0.0, half_space_delay=0.0, interfaces=None, damage=None):
        self.signal = signal if signal is not None else SignalConfig()
        self.acquisition = acquisition if acquisition is not None else AcquisitionConfig()
        self.device = torch.device(device)
        self.dtype = _DTYPES[dtype]
        self.cdtype = _COMPLEX[self.dtype]
        self.dispersion = dispersion
        as_pair = lambda v: dict(zip(("forward", "reverse"), v if isinstance(v, (tuple, list)) else (v, v)))
        self.half_space_phase = as_pair(half_space_phase)
        self.half_space_delay = as_pair(half_space_delay)
        self._cache = {}
        self.interfaces, self.damage = {}, {}
        self.set_layers(layers)
        for l, element in (interfaces or {}).items(): self.set_interface(l, element)
        for l, element in (damage or {}).items(): self.set_damage(l, element)

    def __repr__(self):
        names = []
        for l, m in enumerate(self.layers):
            if l in self.interfaces: names.append(f"[{self.interfaces[l]}]")
            names.append(m.name + (f" ({self.damage[l]})" if l in self.damage else ""))
        return f"TransferMatrixModel([{' | '.join(names)}], device={self.device}, dtype={self.dtype}, dispersion={self.dispersion})"

    # -------------------------------------------------------------------------
    # Layers
    # -------------------------------------------------------------------------

    @staticmethod
    def _to_material(layer):
        """Convert a ``Material``, DataFrame row or ``tmm_np`` layer dict to a ``Material``."""
        if isinstance(layer, Material): return layer.replace()
        layer = dict(layer)
        sound_speed = layer.get("sound_speed", None)
        if sound_speed is None: sound_speed = math.sqrt(layer["E"] / layer["density"])
        return Material(name=str(layer.get("name", "layer")), density=float(layer["density"]),
                        sound_speed=float(sound_speed), thickness=float(layer["thickness"]),
                        alpha0=float(layer.get("attenuation", layer.get("alpha0", 0.0))),
                        alpha_power=float(layer.get("alpha_power", 0.0)),
                        f_ref=float(layer.get("f_ref", 1e6)), name_mpl=layer.get("name_mpl", None))

    def set_layers(self, layers):
        """
        Replace the layer stack.

        Parameters
        ----------
        layers : list[Material] or pandas.DataFrame or list[dict]
            Layers ordered from input to output.
        """
        if isinstance(layers, pd.DataFrame): layers = layers.to_dict("records")
        self.layers = [self._to_material(layer) for layer in layers]
        if len(self.layers) < 1: raise ValueError("At least one layer is required")
        self.invalidate_cache()

    def update_layer(self, index, **changes):
        """
        Change properties of one layer, e.g. ``update_layer(2, alpha0=50)``.

        Parameters
        ----------
        index : int
            Layer index.
        **changes
            ``Material`` fields to change.
        """
        self.layers[index] = self.layers[index].replace(**changes)
        self.invalidate_cache()

    def insert_layer(self, index, material):
        """
        Insert a layer, e.g. a thin ``MATERIALS['Air']`` layer to simulate a void.

        Parameters
        ----------
        index : int
            Position of the new layer.
        material : Material
            Layer to insert.
        """
        self.layers.insert(index, self._to_material(material))
        # elements after the new layer move up by one
        self.interfaces = {(l + 1 if l >= index else l): e for l, e in self.interfaces.items()}
        self.damage = {(l + 1 if l >= index else l): e for l, e in self.damage.items()}
        self.invalidate_cache()

    def remove_layer(self, index):
        """Remove the layer at ``index`` (its damage model and the interface in front of it are dropped)."""
        self.layers.pop(index)
        self.interfaces = {(l - 1 if l > index else l): e for l, e in self.interfaces.items() if l != index}
        self.damage = {(l - 1 if l > index else l): e for l, e in self.damage.items() if l != index}
        self.invalidate_cache()

    def set_interface(self, index, element):
        """
        Put a defect element at an interface, e.g. ``set_interface(4, SpringInterface(1e-13))``.

        Parameters
        ----------
        index : int
            Interface between layer ``index - 1`` and layer ``index`` (1 <= index <= L - 1).
        element : InterfaceElement
            Spring, mass-spring or gap element (``tmm_elements.py``). None removes it.
        """
        if element is None: return self.remove_interface(index)
        if not 1 <= index <= len(self.layers) - 1: raise IndexError(f"interface index {index} outside 1..{len(self.layers) - 1}")
        if not isinstance(element, InterfaceElement): raise TypeError("element must be an InterfaceElement")
        self.interfaces[index] = element
        self.invalidate_cache()

    def remove_interface(self, index):
        """Restore a perfect bond at interface ``index``."""
        self.interfaces.pop(index, None)
        self.invalidate_cache()

    def set_damage(self, index, element):
        """
        Put a damage model on a layer, e.g. ``set_damage(3, EffectiveMedium(porosity=0.05))``.

        Parameters
        ----------
        index : int
            Layer index.
        element : EffectiveMedium
            Damage model. None removes it.
        """
        if element is None:
            self.damage.pop(index, None)
        else:
            if not 0 <= index < len(self.layers): raise IndexError(f"layer index {index} outside 0..{len(self.layers) - 1}")
            if not isinstance(element, EffectiveMedium): raise TypeError("element must be an EffectiveMedium")
            self.damage[index] = element
        self.invalidate_cache()

    def element_tensors(self):
        """
        Current parameters of all defect elements as tensors of shape (1,).

        Returns
        -------
        dict[str, torch.Tensor]
            Keys ``'interface{l}.{name}'`` and ``'damage{l}.{name}'``.
        """
        out = {}
        for prefix, elements in (("interface", self.interfaces), ("damage", self.damage)):
            for l, e in elements.items():
                for k, v in e.params.items(): out[f"{prefix}{l}.{k}"] = self.as_tensor([v])
        return out

    def _element_params(self, prefix, index, element, elements):
        """Parameter tensors of one element, taking overrides from ``elements``."""
        return {k: (elements[f"{prefix}{index}.{k}"] if elements and f"{prefix}{index}.{k}" in elements
                    else self.as_tensor(v)) for k, v in element.params.items()}

    def _apply_damage(self, props, elements=None, reverse=False):
        """Layer properties with the damage models applied (``reverse``: props are in flipped order)."""
        if not self.damage: return props
        L = props["density"].shape[-1]
        cols = {k: list(v.unbind(-1)) for k, v in props.items()}
        for l, element in self.damage.items():
            pos = L - 1 - l if reverse else l
            layer = {k: cols[k][pos] for k in ("density", "sound_speed", "alpha0")}
            new = element.apply(layer, self._element_params("damage", l, element, elements))
            for k, v in new.items(): cols[k][pos] = v
        shape = torch.broadcast_shapes(*[c.shape for col in cols.values() for c in col])
        return {k: torch.stack([c.expand(shape) for c in col], -1) for k, col in cols.items()}

    def substack(self, indices):
        """
        New model with a subset of the layers (same signal, acquisition and device).

        Parameters
        ----------
        indices : slice or list[int]
            Layers to keep.

        Returns
        -------
        TransferMatrixModel
        """
        idx = list(range(len(self.layers)))[indices] if isinstance(indices, slice) else list(indices)
        new = {old: i for i, old in enumerate(idx)}
        interfaces = {new[l]: e.copy() for l, e in self.interfaces.items() if l in new and l - 1 in new and new[l] == new[l - 1] + 1}
        damage = {new[l]: e.copy() for l, e in self.damage.items() if l in new}
        return TransferMatrixModel([self.layers[i] for i in idx], self.signal, self.acquisition, self.device, self.dtype,
                                   self.dispersion, tuple(self.half_space_phase.values()), tuple(self.half_space_delay.values()),
                                   interfaces, damage)

    def invalidate_cache(self):
        """Clear cached transfer matrices (called whenever layers change)."""
        self._cache = {k: v for k, v in self._cache.items() if k in ("freqs", "bandpass")}

    @property
    def layers_df(self):
        """Layer properties as a DataFrame (``tmm_np`` layout)."""
        return material_table(self.layers)

    def layer_tensors(self):
        """
        Layer properties as tensors of shape (L,) on the model's device.

        Returns
        -------
        dict[str, torch.Tensor]
            Keys ``sound_speed``, ``density``, ``thickness``, ``alpha0``,
            ``alpha_power`` and ``f_ref``.
        """
        return {k: self.as_tensor([getattr(m, k) for m in self.layers]) for k in MATERIAL_FIT_KEYS + ("f_ref",)}

    # -------------------------------------------------------------------------
    # Device helpers
    # -------------------------------------------------------------------------

    def to(self, device=None, dtype=None):
        """
        Move the model to another device and/or dtype (in place).

        Parameters
        ----------
        device : str or torch.device, optional
        dtype : str or torch.dtype, optional

        Returns
        -------
        TransferMatrixModel
            ``self``.
        """
        if device is not None: self.device = torch.device(device)
        if dtype is not None:
            self.dtype = _DTYPES[dtype]
            self.cdtype = _COMPLEX[self.dtype]
        self._cache = {}
        return self

    def as_tensor(self, x, complex_=False):
        """Convert ``x`` to a tensor with the model's device and (complex) dtype."""
        return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x,
                               dtype=self.cdtype if complex_ else self.dtype, device=self.device)

    @staticmethod
    def to_numpy(x):
        """Convert a tensor (or anything array-like) to a NumPy array."""
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    # -------------------------------------------------------------------------
    # Physics
    # -------------------------------------------------------------------------

    @property
    def freqs(self):
        """Non-negative FFT frequencies (Hz) of the padded record, shape (F,)."""
        if "freqs" not in self._cache:
            self._cache["freqs"] = torch.fft.rfftfreq(self.signal.n_total, self.signal.dt,
                                                      dtype=self.dtype, device=self.device)
        return self._cache["freqs"]

    @staticmethod
    def impedance(density, sound_speed):
        """Acoustic impedance Z = rho * c."""
        return density * sound_speed

    @staticmethod
    def reflection_coefficient(z1, z2):
        """Pressure reflection coefficient from medium 1 into medium 2."""
        return (z2 - z1) / (z1 + z2)

    @staticmethod
    def transmission_coefficient(z1, z2):
        """Pressure transmission coefficient from medium 1 into medium 2."""
        return 2 * z2 / (z1 + z2)

    def attenuation(self, freqs, props):
        """
        Power-law attenuation alpha(f) in Np/m.

        Parameters
        ----------
        freqs : torch.Tensor
            Frequencies, shape (F,).
        props : dict[str, torch.Tensor]
            Layer properties, each of shape (..., L).

        Returns
        -------
        torch.Tensor
            Shape (..., L, F).
        """
        f_ratio = freqs.abs().clamp_min(1.0) / props["f_ref"][..., None]  # clamp keeps d/dn finite at f = 0
        return props["alpha0"][..., None] * f_ratio ** props["alpha_power"][..., None]

    def phase_velocity(self, freqs, props):
        """
        Phase velocity c(f) in m/s, with Kramers-Kronig dispersion if enabled.

        Parameters
        ----------
        freqs : torch.Tensor
            Frequencies, shape (F,).
        props : dict[str, torch.Tensor]
            Layer properties, each of shape (..., L).

        Returns
        -------
        torch.Tensor
            Shape (..., L, F) with dispersion, otherwise (..., L, 1).
        """
        c0 = props["sound_speed"][..., None]
        if not self.dispersion: return c0
        f_ref = props["f_ref"][..., None]
        f_ratio = freqs.abs().clamp_min(1.0) / f_ref
        inv_c = 1 / c0 + props["alpha0"][..., None] / (2 * math.pi * f_ref) * kramers_kronig_term(
            props["alpha_power"][..., None], f_ratio)
        return 1 / inv_c

    def propagation_exponents(self, freqs, props):
        """
        Complex propagation exponent gamma = i k + alpha for each layer.

        ``P = diag(exp(gamma d), exp(-gamma d))``.

        Returns
        -------
        torch.Tensor
            Complex, shape (..., L, F).
        """
        k = 2 * math.pi * freqs / self.phase_velocity(freqs, props)
        alpha = self.attenuation(freqs, props)
        k, alpha = torch.broadcast_tensors(k, alpha)
        return torch.complex(alpha, k)

    def transfer_matrix(self, props=None, freqs=None, return_layers=False, elements=None):
        """
        Transfer matrix of the stack, T = Phi P_0 D_01 P_1 ... D_{L-2,L-1} P_{L-1}.

        Phi is the forward half-space phase matrix (identity when
        ``half_space_phase['forward']`` and ``half_space_delay['forward']`` are 0).

        Parameters
        ----------
        props : dict[str, torch.Tensor], optional
            Layer properties of shape (..., L). Defaults to the model's layers
            (in which case the result is cached).
        freqs : torch.Tensor, optional
            Frequencies (F,). Defaults to ``self.freqs``.
        return_layers : bool, optional
            Also return the cumulative matrix after each layer.
        elements : dict[str, torch.Tensor], optional
            Overrides of defect-element parameters (see ``element_tensors``).

        Returns
        -------
        torch.Tensor
            Complex, shape (..., F, 2, 2). With ``return_layers`` a tuple
            ``(T, T_layers)`` with ``T_layers`` of shape (L, ..., F, 2, 2).
        """
        use_cache = props is None and freqs is None and elements is None
        theta = self.half_space_theta(self.freqs if freqs is None else freqs)
        phi = torch.stack([torch.exp(1j * theta), torch.exp(-1j * theta)], -1)[..., None]   # rows of Phi: (..., F, 2, 1)
        if use_cache and "T" in self._cache and not return_layers: return phi * self._cache["T"]

        out = self._scaled_transfer_matrix(props, freqs, return_layers, elements)
        stack = lambda m, s: torch.stack([torch.stack([m[0], m[1]], -1), torch.stack([m[2], m[3]], -1)], -2) * torch.exp(s)[..., None, None]
        T = stack(out[0], out[1])
        if use_cache: self._cache["T"] = T           # cached without Phi, so changing the half-space phase needs no invalidation
        if return_layers: return phi * T, phi * torch.stack([stack(h, s) for h, s in out[2]])
        return phi * T

    def half_space_theta(self, freqs, reverse=False, phase=None, delay=None):
        """
        Half-space phase theta(f) = phi_0 + 2 pi f tau_0.

        Parameters
        ----------
        freqs : torch.Tensor
            Frequencies (F,).
        reverse : bool, optional
            Use the reverse-direction values.
        phase, delay : float or torch.Tensor, optional
            Override phi_0 (rad) / tau_0 (s); tensors may have batch shape (...).

        Returns
        -------
        torch.Tensor
            Real, shape (..., F).
        """
        side = "reverse" if reverse else "forward"
        phase = self.half_space_phase[side] if phase is None else phase
        delay = self.half_space_delay[side] if delay is None else delay
        phase, delay = self.as_tensor(phase)[..., None], self.as_tensor(delay)[..., None]
        return phase + 2 * math.pi * freqs * delay

    def _scaled_transfer_matrix(self, props=None, freqs=None, return_layers=False, elements=None, reverse=False):
        """
        Transfer matrix with the growing factors exp(gamma_l d_l) taken out.

        Since P_l = exp(gamma_l d_l) diag(1, exp(-2 gamma_l d_l)), T = exp(sum gamma_l d_l) T_s,
        where every factor in T_s has magnitude <= 1 for alpha >= 0. This avoids
        overflow for strongly attenuating layers / high frequencies (needed for
        the power-law attenuation, which grows quickly towards Nyquist).

        Defect elements: damage models change the layer properties first; at an
        interface with an element, D is replaced by G = W_n^-1 S W_m (``tmm_elements.py``),
        whose own scale factor (gap layers) is added to log_scale.

        Parameters
        ----------
        elements : dict[str, torch.Tensor], optional
            Overrides of defect-element parameters.
        reverse : bool, optional
            ``props`` are in flipped (reverse-direction) order; element positions are mirrored.

        Returns
        -------
        tuple
            ``((a, b, c, d), log_scale[, history])`` with T_s = [[a, b], [c, d]], each (..., F),
            and log_scale = sum_l gamma_l d_l (complex, (..., F)).
        """
        props = self.layer_tensors() if props is None else props
        freqs = self.freqs if freqs is None else freqs
        props = self._apply_damage(props, elements, reverse)
        L = props["density"].shape[-1]
        at = {(L - l if reverse else l): (l, e) for l, e in self.interfaces.items()}   # position -> (original index, element)
        omega = 2 * math.pi * freqs

        gamma = self.propagation_exponents(freqs, props)            # (..., L, F)
        gd = gamma * props["thickness"][..., None].to(gamma.dtype)
        e2 = torch.exp(-2 * gd)                                     # |e2| <= 1 for alpha >= 0

        z = self.impedance(props["density"], props["sound_speed"])     # (..., L)
        r = self.reflection_coefficient(z[..., :-1], z[..., 1:])[..., None]   # (..., L-1, 1)
        t = self.transmission_coefficient(z[..., :-1], z[..., 1:])[..., None]

        # T_s = [[a, b], [c, d]]; start with P_0 / exp(gamma_0 d_0) = diag(1, e2_0)
        a, d_ = torch.ones_like(e2[..., 0, :]), e2[..., 0, :]
        b, c = torch.zeros_like(a), torch.zeros_like(a)
        log_scale = gd[..., 0, :]
        history = [((a, b, c, d_), log_scale)] if return_layers else None

        for l in range(1, gamma.shape[-2]):
            e2l = e2[..., l, :]
            if l in at:
                # T @ G @ P_l with the defect interface matrix G = W_{l-1}^-1 S W_l
                index, element = at[l]
                s, s_log = element.state_matrix(omega, self._element_params("interface", index, element, elements), self)
                g00, g01, g10, g11 = state_to_wave(s, z[..., l - 1, None], z[..., l, None])
                a, b, c, d_ = (a * g00 + b * g10, (a * g01 + b * g11) * e2l, c * g00 + d_ * g10, (c * g01 + d_ * g11) * e2l)
                if s_log is not None: log_scale = log_scale + s_log
            else:
                rl, tl = r[..., l - 1, :], t[..., l - 1, :]
                # T @ D_{l-1,l} @ P_l with D = [[1, r], [r, 1]] / t and P_l / exp(gamma_l d_l) = diag(1, e2_l)
                a, b, c, d_ = ((a + b * rl) / tl, (a * rl + b) / tl * e2l, (c + d_ * rl) / tl, (c * rl + d_) / tl * e2l)
            log_scale = log_scale + gd[..., l, :]
            if return_layers: history.append(((a, b, c, d_), log_scale))

        return ((a, b, c, d_), log_scale, history) if return_layers else ((a, b, c, d_), log_scale)

    def layer_transfer_matrices(self, props=None, freqs=None):
        """
        Cumulative transfer matrix after each layer, shape (L, ..., F, 2, 2).

        Entry ``l`` is the transfer matrix of the substack ``layers[:l+1]``.
        """
        return self.transfer_matrix(props, freqs, return_layers=True)[1]

    def responses(self, props=None, freqs=None, reverse=False, half_space_phase=None, half_space_delay=None, elements=None):
        """
        Transmission and reflection responses from one transfer matrix evaluation.

        Parameters
        ----------
        props : dict[str, torch.Tensor], optional
            Layer properties (..., L). Defaults to the model's layers.
        freqs : torch.Tensor, optional
            Frequencies (F,). Defaults to ``self.freqs``.
        reverse : bool, optional
            Evaluate the stack in reverse order (wave entering from the last layer).
        half_space_phase, half_space_delay : float or torch.Tensor, optional
            Override the input half-space phase phi_0 (rad) and delay tau_0 (s).
            Default: ``self.half_space_phase`` / ``self.half_space_delay`` for the direction.
        elements : dict[str, torch.Tensor], optional
            Overrides of defect-element parameters (see ``element_tensors``).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``H_t = 1 / T_00`` and ``H_r = T_10 / T_00`` of ``Phi T``, each (..., F):
            the half-space phase theta gives H_t exp(-i theta) and H_r exp(-2 i theta).
        """
        key = ("responses", reverse)
        use_cache = props is None and freqs is None and elements is None
        if use_cache and key in self._cache:
            H_t, H_r = self._cache[key]
        else:
            if reverse:
                props = self.layer_tensors() if props is None else props
                props = {k: v.flip(-1) for k, v in props.items()}
            (a, b, c, d), log_scale = self._scaled_transfer_matrix(props, freqs, elements=elements, reverse=reverse)
            H_t, H_r = torch.exp(-log_scale) / a, c / a          # 1 / T_00 and T_10 / T_00 (scale cancels)
            if use_cache: self._cache[key] = (H_t, H_r)
        theta = self.half_space_theta(self.freqs if freqs is None else freqs, reverse, half_space_phase, half_space_delay)
        if not theta.requires_grad and not torch.any(theta != 0): return H_t, H_r   # keep the graph when theta is fitted
        shift = torch.exp(-1j * theta)
        return H_t * shift, H_r * shift ** 2

    def transmission_response(self, props=None, freqs=None):
        """Frequency-domain transmission response 1 / T_00, shape (..., F)."""
        return self.responses(props, freqs)[0]

    def reflection_response(self, props=None, freqs=None):
        """Frequency-domain reflection response T_10 / T_00, shape (..., F)."""
        return self.responses(props, freqs)[1]

    def energy_check(self, props=None, freqs=None):
        """
        Energy balance |R|^2 + (Z_in / Z_out) |T|^2 per frequency.

        The impedance weight is required because R and T are pressure ratios:
        intensity is p^2 / (2 Z). The total is 1 for a lossless stack and < 1 with
        attenuation.

        Returns
        -------
        pandas.DataFrame
            Mean over the band where the responses are evaluated.
        """
        props = self.layer_tensors() if props is None else props
        H_t, H_r = self.responses(props, freqs)
        z = self.impedance(props["density"], props["sound_speed"])
        R2 = H_r.abs() ** 2
        T2 = H_t.abs() ** 2 * (z[..., 0] / z[..., -1])[..., None]
        df = pd.DataFrame({"reflected": [R2.mean().item()], "transmitted": [T2.mean().item()],
                           "total": [(R2 + T2).mean().item()], "max |total - 1|": [(R2 + T2 - 1).abs().max().item()]})
        return df

    # -------------------------------------------------------------------------
    # Signals
    # -------------------------------------------------------------------------

    @property
    def time(self):
        """Time axis (s) as a tensor, shape (n_samples,)."""
        return self.as_tensor(self.signal.time)

    def morlet_pulse(self, f0=None, sigma=None, t0=None, amplitude=None, phase=None, t=None):
        """
        Real Morlet (Gabor) pulse A exp(-(t - t0)^2 / (2 sigma^2)) cos(2 pi f0 (t - t0) + phase).

        Parameters default to ``self.signal``. Parameters may be tensors with
        batch shape (...), giving pulses of shape (..., n_samples).

        Returns
        -------
        torch.Tensor
            Pulse of shape (..., n_samples).
        """
        s = self.signal
        t = self.time if t is None else self.as_tensor(t)
        f0, sigma, t0, amplitude, phase = [self.as_tensor(v if v is not None else d)[..., None] for v, d in
                                           zip((f0, sigma, t0, amplitude, phase), (s.f0, s.sigma, s.t0, s.amplitude, s.phase))]
        tau = t - t0
        return amplitude * torch.exp(-0.5 * (tau / sigma) ** 2) * torch.cos(2 * math.pi * f0 * tau + phase)

    def pad_signal(self, x):
        """Zero-pad the last axis by ``signal.pad_before`` / ``signal.pad_after``."""
        return torch.nn.functional.pad(self.as_tensor(x), (self.signal.pad_before, self.signal.pad_after))

    def unpad_signal(self, x):
        """Remove the zero padding added by ``pad_signal``."""
        return x[..., self.signal.pad_before:self.signal.pad_before + self.signal.n_samples]

    def spectrum(self, x, phase_correct=True):
        """
        One-sided spectrum of a (padded) waveform.

        Parameters
        ----------
        x : array_like or torch.Tensor
            Waveform(s), shape (..., n_samples).
        phase_correct : bool, optional
            Multiply by exp(-i 2 pi f t_first) so the phase refers to t = 0 rather
            than to the first sample (see summary.md, "Discretizing the time signal").

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Frequencies (F,) and spectrum (..., F).
        """
        X = torch.fft.rfft(self.pad_signal(x), n=self.signal.n_total)
        if phase_correct:
            t_first = self.signal.t_start - self.signal.pad_before * self.signal.dt
            X = X * torch.exp(-2j * math.pi * self.freqs.to(self.cdtype) * t_first)
        return self.freqs, X

    def apply_response(self, waveform, response):
        """
        Apply a one-sided frequency response to real waveform(s).

        Parameters
        ----------
        waveform : array_like or torch.Tensor
            Shape (..., n_samples).
        response : torch.Tensor
            Complex response at ``self.freqs``, shape (..., F).

        Returns
        -------
        torch.Tensor
            Real waveform(s), shape (..., n_samples).
        """
        X = torch.fft.rfft(self.pad_signal(waveform), n=self.signal.n_total)
        return self.unpad_signal(torch.fft.irfft(X * response, n=self.signal.n_total))

    def propagate_waveform(self, waveform, props=None):
        """Waveform transmitted through the stack."""
        return self.apply_response(waveform, self.transmission_response(props))

    def reflect_waveform(self, waveform, props=None):
        """Waveform reflected from the stack."""
        return self.apply_response(waveform, self.reflection_response(props))

    def total_waveform(self, waveform, props=None):
        """Transmitted + reflected waveform (as in ``tmm_np.total_waveform``)."""
        H_t, H_r = self.responses(props)
        return self.apply_response(waveform, H_t + H_r)

    def envelope(self, x):
        """
        Hilbert envelope |analytic signal| along the last axis (torch, differentiable).

        Parameters
        ----------
        x : torch.Tensor
            Real waveform(s), shape (..., N).

        Returns
        -------
        torch.Tensor
            Envelope, shape (..., N).
        """
        x = self.as_tensor(x)
        n = x.shape[-1]
        h = torch.zeros(n, dtype=self.dtype, device=self.device)
        h[0] = 1
        if n % 2 == 0: h[n // 2] = 1; h[1:n // 2] = 2
        else: h[1:(n + 1) // 2] = 2
        return torch.fft.ifft(torch.fft.fft(x) * h).abs()

    # -------------------------------------------------------------------------
    # Preprocessing (matches AcousticDatabase.setup_preprocessed_data)
    # -------------------------------------------------------------------------

    @property
    def butter_sos(self):
        """Butterworth bandpass second-order sections (as ``AcousticDatabase._build_filter_sos``)."""
        acq = self.acquisition
        return sp_signal.butter(acq.filter_order, list(acq.filter_band(self.signal.f_s)),
                                btype="bandpass", fs=self.signal.f_s, output="sos")

    @property
    def bandpass_response(self):
        """
        Zero-phase bandpass response |H_butter(f)|^2 at ``self.freqs``.

        Filtering forward and backward (``sosfiltfilt``) multiplies the spectrum
        by |H|^2, so this is the frequency-domain equivalent (without the edge padding).
        """
        if "bandpass" not in self._cache:
            freqz = getattr(sp_signal, "freqz_sos", None) or sp_signal.sosfreqz
            _, h = freqz(self.butter_sos, worN=self.to_numpy(self.freqs).astype(float), fs=self.signal.f_s)
            self._cache["bandpass"] = self.as_tensor(np.abs(h) ** 2)
        return self._cache["bandpass"]

    def bandpass_filter(self, x, backend="torch"):
        """
        Butterworth bandpass filter, same settings as the data preprocessing.

        Parameters
        ----------
        x : array_like or torch.Tensor
            Waveform(s), shape (..., n_samples).
        backend : str, optional
            ``'torch'``: frequency-domain |H|^2 (differentiable, GPU). ``'scipy'``:
            ``scipy.signal.sosfiltfilt`` on CPU, identical to the preprocessing of
            measured data. Default ``'torch'``.

        Returns
        -------
        torch.Tensor or numpy.ndarray
            Filtered waveform(s); NumPy for the scipy backend.
        """
        if backend == "scipy": return sp_signal.sosfiltfilt(self.butter_sos, self.to_numpy(x), axis=-1)
        if backend == "torch": return self.apply_response(x, self.bandpass_response.to(self.cdtype))
        raise ValueError("backend must be 'torch' or 'scipy'")

    def _level(self, level):
        """Resolve ``level='auto'`` to the acquisition clip level."""
        return self.acquisition.clip_level if isinstance(level, str) and level == "auto" else level

    def voltage_cutoff(self, x, level="auto", mode="hard"):
        """
        Clip a generated waveform at the oscilloscope range, as the scope does.

        Parameters
        ----------
        x : torch.Tensor
            Waveform(s).
        level : float, 'auto' or None
            Clip level in waveform units. ``'auto'`` uses
            ``acquisition.clip_level`` (voltageRange / 2, in mV). None returns ``x``.
        mode : str, optional
            ``'hard'``: clamp (what the scope records). ``'soft'``: L tanh(x / L),
            smooth so gradients do not vanish. Default ``'hard'``.

        Returns
        -------
        torch.Tensor
        """
        level = self._level(level)
        if level is None: return x
        if mode == "hard": return torch.clamp(x, -level, level)
        if mode == "soft": return level * torch.tanh(x / level)
        raise ValueError("mode must be 'hard' or 'soft'")

    def saturation_mask(self, x, level="auto", tol=None):
        """
        Boolean mask of saturated (clipped) samples in measured data.

        Parameters
        ----------
        x : array_like or torch.Tensor
            Raw (unfiltered) waveform(s).
        level : float, 'auto' or None
            Clip level; ``'auto'`` uses ``acquisition.clip_level``.
        tol : float, optional
            Relative tolerance; default ``acquisition.clip_tolerance``.

        Returns
        -------
        torch.Tensor
            Boolean tensor, True where |x| >= level (1 - tol).
        """
        level = self._level(level)
        x = self.as_tensor(x)
        if level is None: return torch.zeros_like(x, dtype=torch.bool)
        tol = self.acquisition.clip_tolerance if tol is None else tol
        return x.abs() >= level * (1 - tol)

    # -------------------------------------------------------------------------
    # Simulation
    # -------------------------------------------------------------------------

    def simulate(self, waveform=None, props=None, bandpass=False, cutoff=True, cutoff_mode="hard", reverse=False):
        """
        Simulate transmitted and reflected (echo) waveforms.

        Pipeline: input -> TMM response -> (bandpass) -> (voltage cutoff), using a
        single FFT pair.

        Parameters
        ----------
        waveform : array_like or torch.Tensor, optional
            Input waveform (..., n_samples). Default: Morlet from ``self.signal``.
        props : dict[str, torch.Tensor], optional
            Layer properties (..., L). Default: the model's layers.
        bandpass : bool, optional
            Apply the preprocessing bandpass. Default False.
        cutoff : bool, optional
            Clip at the oscilloscope range (``acquisition.clip_level``). Default True.
        cutoff_mode : str, optional
            ``'hard'`` or ``'soft'``, see ``voltage_cutoff``.
        reverse : bool, optional
            Send the wave in from the last layer.

        Returns
        -------
        dict[str, torch.Tensor]
            ``input``, ``transmission`` and ``echo`` waveforms.
        """
        waveform = self.morlet_pulse() if waveform is None else self.as_tensor(waveform)
        H_t, H_r = self.responses(props, reverse=reverse)
        if bandpass:
            H_bp = self.bandpass_response.to(self.cdtype)
            H_t, H_r = H_t * H_bp, H_r * H_bp
        out = {"input": waveform, "transmission": self.apply_response(waveform, H_t),
               "echo": self.apply_response(waveform, H_r)}
        if cutoff:
            out = {k: self.voltage_cutoff(v, mode=cutoff_mode) for k, v in out.items()}
        return out

    # -------------------------------------------------------------------------
    # Acoustic paths (ported from tmm_np.py)
    # -------------------------------------------------------------------------

    @staticmethod
    def generate_acoustic_paths(num_layers=2, max_order=1):
        """
        All reflection and transmission paths up to ``max_order`` reflections (DFS).

        Parameters
        ----------
        num_layers : int
            Number of layers.
        max_order : int
            Maximum number of reflection events.

        Returns
        -------
        list[tuple]
            ``(type, path, order)`` with ``type`` in {'Transmission', 'Reflection'}
            and ``path`` a list of layer indices and 'R(i|j)' reflection labels.
        """
        substrate = num_layers
        completed_paths = []
        stack = [(0, 1, 0, [0])]  # (layer, direction, order, path)

        while stack:
            layer, direction, order, path = stack.pop()
            if direction == 1:
                next_layer = layer + 1
                if next_layer == substrate:
                    completed_paths.append(('Transmission', path + ['exit'], order))
                    continue
                stack.append((next_layer, 1, order, path + [next_layer]))
                if order + 1 <= max_order:
                    stack.append((layer, -1, order + 1, path + [f"R({layer}|{next_layer})", layer]))
            else:
                next_layer = layer - 1
                if next_layer == -1:
                    completed_paths.append(('Reflection', path + ['exit'], order))
                    continue
                stack.append((next_layer, -1, order, path + [next_layer]))
                if order + 1 <= max_order:
                    stack.append((layer, 1, order + 1, path + [f"R({next_layer}|{layer})", layer]))
        return completed_paths

    @staticmethod
    def print_paths(paths, return_paths=False):
        """Print transmission then reflection paths, shortest first."""
        transmission = sorted([p for p in paths if p[0] == 'Transmission'], key=lambda x: len(x[1]))
        reflection = sorted([p for p in paths if p[0] == 'Reflection'], key=lambda x: len(x[1]))
        for _, path, order in transmission: print(f"Transmission: {order} | Path: {' -> '.join(map(str, path))}")
        for _, path, order in reflection: print(f"Reflection: {order} | Path: {' -> '.join(map(str, path))}")
        if return_paths: return transmission, reflection

    def theoretical_path_time(self, acoustic_path):
        """
        Time of flight of one acoustic path, sum of d / c over the layers visited.

        Parameters
        ----------
        acoustic_path : tuple
            Path from ``generate_acoustic_paths``.

        Returns
        -------
        float
            Delay in s.
        """
        idx = [p for p in acoustic_path[1] if isinstance(p, (int, np.integer))]
        return float(sum(self.layers[i].thickness / self.layers[i].sound_speed for i in idx))

    def theoretical_path_times(self, paths, verbose=False, unique=True, tolerance=1e-9):
        """
        Delays of all transmission and reflection paths.

        Parameters
        ----------
        paths : list[tuple]
            Paths from ``generate_acoustic_paths``.
        verbose : bool, optional
            Print the delays.
        unique : bool, optional
            Merge delays closer than ``tolerance``. Default True.
        tolerance : float, optional
            Merge tolerance in s.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Sorted transmission and reflection delays (s).
        """
        out = []
        for kind in ("Transmission", "Reflection"):
            delays = np.sort([self.theoretical_path_time(p) for p in paths if p[0] == kind])
            if unique and len(delays): delays = delays[np.concatenate(([True], np.diff(delays) > tolerance))]
            out.append(delays)
        if verbose:
            print(f"Theoretical transmission delays: {out[0]}")
            print(f"Theoretical reflection delays: {out[1]}")
        return tuple(out)

    @staticmethod
    def find_peak_inds(envelope, prominence=0.01):
        """Indices of envelope peaks (``scipy.signal.find_peaks``)."""
        return sp_signal.find_peaks(TransferMatrixModel.to_numpy(envelope), prominence=prominence)[0]

    def compare_peak_times(self, transmitted_envelope, reflected_envelope, paths, tolerance=1e-9):
        """
        Compare TMM envelope peak times with the theoretical path delays.

        Returns
        -------
        dict[str, pandas.DataFrame]
            ``'Transmitted'`` and ``'Reflected'`` tables of (TMM peak, theoretical) times.
        """
        t = self.signal.time
        tables = {}
        for envelope, delays, label in zip((transmitted_envelope, reflected_envelope),
                                           self.theoretical_path_times(paths, tolerance=tolerance),
                                           ("Transmitted", "Reflected")):
            peak_times = t[self.find_peak_inds(envelope)]
            n = min(len(peak_times), len(delays))
            tables[label] = pd.DataFrame({"TMM peak (s)": peak_times[:n], "theoretical (s)": delays[:n]})
        return tables

    # -------------------------------------------------------------------------
    # Visualization (static matplotlib; no interactive widgets)
    # -------------------------------------------------------------------------

    def plot_layers(self, ax=None, show_layers="all", aspect_scale=12, title="Layer stack", min_width=None):
        """
        Horizontal bar chart of the layer stack.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
        show_layers : 'all' or list[int]
            Layers to draw (others are left blank).
        aspect_scale : float
            Figure width per total thickness (before capping at ``FIG_WIDTH``).
        title : str
        min_width : float, optional
            Minimum drawn width (m) so zero-thickness half-spaces stay visible.
            Default 3% of the stack.

        Returns
        -------
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        """
        thickness = np.array([m.thickness for m in self.layers])
        min_width = 0.03 * max(thickness.sum(), 1e-6) if min_width is None else min_width
        widths = np.maximum(thickness, min_width)
        if ax is None: fig, ax = plt.subplots(figsize=(min(widths.sum() * aspect_scale * 100, FIG_WIDTH), 3))
        else: fig = ax.figure

        show = range(len(self.layers)) if show_layers == "all" else show_layers
        colors = plt.cm.viridis(np.linspace(0, 1, len(self.layers)))
        x = 0.0
        for i, (m, w) in enumerate(zip(self.layers, widths)):
            if i in show:
                ax.barh(0.5, w, left=x, height=1, alpha=0.5, color=colors[i], edgecolor="black",
                        hatch="//" if m.thickness == 0 else None)
                ax.text(x + w / 2, 0.5, m.name_mpl, ha="center", va="center", rotation=90)
            x += w
        ax.set(xlim=(0, x), ylim=(0, 1), yticks=[], xlabel="Depth (m, half-spaces hatched)", title=title)
        return fig, ax

    @staticmethod
    def plot_waveforms(t, waveforms, envelopes=None, labels=None, ax=None, title="Waveforms",
                       x_label="Time (μs)", y_label="Amplitude (mV)"):
        """
        Plot waveforms (and optional dashed envelopes) against time in μs.

        Parameters
        ----------
        t : array_like
            Time in s.
        waveforms : list[array_like]
        envelopes : list[array_like], optional
        labels : list[str], optional
        ax : matplotlib.axes.Axes, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        to_np = TransferMatrixModel.to_numpy
        if ax is None: _, ax = plt.subplots(figsize=(FIG_WIDTH, 3))
        t_us = to_np(t) * 1e6
        for i, w in enumerate(waveforms):
            line, = ax.plot(t_us, to_np(w), lw=1, label=labels[i] if labels else None)
            if envelopes is not None:
                ax.plot(t_us, to_np(envelopes[i]), ls="--", lw=1, color=line.get_color())
        ax.set(xlabel=x_label, ylabel=y_label, title=title)
        if labels: ax.legend()
        return ax

    def plot_response(self, f_max=10e6, ax=None, reverse=False):
        """
        Magnitude and phase of the transmission and reflection responses.

        Parameters
        ----------
        f_max : float
            Upper frequency limit (Hz).
        ax : array of 2 matplotlib.axes.Axes, optional
        reverse : bool, optional
            Plot the reversed stack.

        Returns
        -------
        numpy.ndarray of matplotlib.axes.Axes
        """
        if ax is None: _, ax = plt.subplots(2, 1, figsize=(FIG_WIDTH, 6), sharex=True)
        f = self.to_numpy(self.freqs)
        sel = f <= f_max
        for H, label in zip(self.responses(reverse=reverse), ("Transmission", "Reflection")):
            H = self.to_numpy(H)[sel]
            ax[0].plot(f[sel] / 1e6, np.abs(H), label=label)
            ax[1].plot(f[sel] / 1e6, np.unwrap(np.angle(H)), label=label)
        ax[0].set(ylabel="|H|", title="Stack response")
        ax[1].set(ylabel="Phase (rad, unwrapped)", xlabel="Frequency (MHz)")
        ax[0].legend()
        return ax

    def plot_results(self, results=None, crop=None, show_envelopes=True):
        """
        Layer stack above input / transmitted / reflected waveforms.

        Parameters
        ----------
        results : dict[str, torch.Tensor], optional
            Output of ``simulate``. Computed with defaults if None.
        crop : slice, optional
            Sample range to plot.
        show_envelopes : bool, optional

        Returns
        -------
        tuple[matplotlib.figure.Figure, numpy.ndarray]
        """
        results = self.simulate() if results is None else results
        crop = slice(None) if crop is None else crop
        fig, ax = plt.subplots(2, 1, figsize=(FIG_WIDTH, 0.45 * FIG_WIDTH), height_ratios=[1, 2])
        self.plot_layers(ax=ax[0])
        keys = ["input", "transmission", "echo"]
        waves = [self.to_numpy(results[k])[..., crop] for k in keys]
        envs = [self.to_numpy(self.envelope(self.as_tensor(w))) for w in waves] if show_envelopes else None
        self.plot_waveforms(self.signal.time[crop], waves, envs, labels=["Input", "Transmitted", "Reflected"], ax=ax[1])
        fig.tight_layout()
        return fig, ax

    def plot_acoustic_path(self, acoustic_path, ax, y_start=0.1, y_step=0.1, title=None):
        """
        Overlay one acoustic ray path on a ``plot_layers`` axis.

        Parameters
        ----------
        acoustic_path : tuple
            Path from ``generate_acoustic_paths``.
        ax : matplotlib.axes.Axes
            Axis returned by ``plot_layers``.
        y_start, y_step : float
            Start height and climb per reflection.
        title : str, optional

        Returns
        -------
        matplotlib.axes.Axes
        """
        kind, path, order = acoustic_path
        y_step = min(y_step, 1 / 2 ** order)
        color = "orange" if kind == "Transmission" else "green"
        ylim = ax.get_ylim()
        edges = np.concatenate(([0], np.cumsum([m.thickness for m in self.layers])))
        direction, y = 1, y_start
        for step in path[:-1]:
            if isinstance(step, (int, np.integer)):
                x0, x1 = (edges[step], edges[step + 1]) if direction == 1 else (edges[step + 1], edges[step])
                y_new = y if direction == 1 else y + y_step
                ax.annotate("", xy=(x1, y_new), xytext=(x0, y),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=12, shrinkA=0, shrinkB=0))
                y = y_new
            elif isinstance(step, str) and step.startswith("R"):
                direction *= -1
            else:
                raise ValueError(f"Unrecognized path element: {step!r}")
        ax.set_ylim(*ylim)
        if title is not None: ax.set_title(title)
        return ax

    @staticmethod
    def clear_acoustic_path(ax):
        """Remove path arrows drawn by ``plot_acoustic_path``."""
        for child in list(ax.get_children()):
            if isinstance(child, matplotlib.text.Annotation): child.remove()
        return ax

    def plot_theoretical_path_times(self, paths, ax, show_legend=True):
        """Vertical lines at the theoretical transmission / reflection delays."""
        trans, refl = self.theoretical_path_times(paths)
        ax.vlines(trans * 1e6, 0, 1, transform=ax.get_xaxis_transform(), lw=1, color="orange", ls=":",
                  label="Theor. trans. times")
        ax.vlines(refl * 1e6, 0, 1, transform=ax.get_xaxis_transform(), lw=1, color="green", ls=":",
                  label="Theor. refl. times")
        if show_legend: ax.legend()
        return ax

    def plot_peaks(self, envelope, ax, max_peaks=20, label="TMM peaks"):
        """Mark envelope peaks (first ``max_peaks``) on a waveform axis."""
        envelope = self.to_numpy(envelope)
        idx = self.find_peak_inds(envelope)[:max_peaks]
        ax.scatter(self.signal.time[idx] * 1e6, envelope[idx], color="red", marker="x", label=label)
        return ax
