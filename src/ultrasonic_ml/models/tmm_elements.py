"""
Defect surrogates for the transfer matrix model (TMM).

Two kinds of element can be added to a ``TransferMatrixModel`` on top of its layers:

* **Interface elements** sit between layer ``l - 1`` and layer ``l`` and replace the
  perfect-bond interface matrix ``D`` of summary.md (``model.set_interface(l, element)``).
* **Damage models** change the properties of one layer (``model.set_damage(l, model)``).

Every element is parametrized so that all parameters at their lower bound (0, or a
tiny floor for log-scaled ones) mean "no defect". A sparsity penalty in the fitter
(``FitParam.sparsity``) therefore keeps a defect switched off unless the data needs it.

Interface matrices
------------------
Each interface element provides a 2 x 2 state matrix ``S`` acting on the
pressure / particle-velocity state ``(p, v)``, with the same direction convention as
``D`` (left state = S @ right state). In the wave-amplitude basis of summary.md,
``(psi_r, psi_l)`` with ``p = psi_r + psi_l`` and ``v = (psi_r - psi_l) / Z``::

    W_n = [[1, 1], [1 / Z_n, -1 / Z_n]]
    G   = W_n^-1 S W_m          (replaces D_{M_n M_m})

For ``S = I`` (perfect bond) ``G`` equals ``D_{M_n M_m} = (1 / t) [[1, r], [r, 1]]``.
The time convention is exp(+i omega t) (right-moving waves exp(-i k x)), as implied by
the propagation matrix of summary.md with the NumPy FFT, so d/dt -> i omega.

All parameters are tensors with optional batch dimensions (...,); the returned
matrix entries have shape (..., F).
"""

import math

import torch

from .tmm_config import Material, MATERIALS, FitParam


class Element:
    """
    Base class of the defect surrogates.

    Attributes
    ----------
    kind : str
        ``'interface'`` or ``'damage'``.
    params : dict[str, float]
        Current parameter values (SI units).
    """
    kind = None
    param_names = ()

    def __init__(self, **params):
        unknown = set(params) - set(self.param_names)
        if unknown: raise ValueError(f"{type(self).__name__}: unknown parameters {sorted(unknown)}")
        self.params = {k: float(params.get(k, 0.0)) for k in self.param_names}

    def __repr__(self):
        values = ", ".join(f"{k}={v:.3g}" for k, v in self.params.items())
        return f"{type(self).__name__}({values})"

    def copy(self):
        """Independent copy with the same parameters."""
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        new.params = dict(self.params)
        return new

    def fit_params(self):
        """Default ``FitParam`` per parameter (override in subclasses)."""
        raise NotImplementedError


class InterfaceElement(Element):
    """Interface element between two layers; subclasses implement ``state_matrix``."""
    kind = "interface"

    def state_matrix(self, omega, params, model):
        """
        State matrix S in the (p, v) basis.

        Parameters
        ----------
        omega : torch.Tensor
            Angular frequencies (F,).
        params : dict[str, torch.Tensor]
            Parameter tensors, each of batch shape (...,).
        model : TransferMatrixModel
            For dtype / attenuation helpers.

        Returns
        -------
        tuple
            ``((s00, s01, s10, s11), log_scale)``: complex entries of shape (..., F)
            (broadcastable), and a complex log scale factor taken out of S
            (None if S needs no scaling).
        """
        raise NotImplementedError


def _col(x):
    """Add the frequency axis to a parameter tensor."""
    return x[..., None]


class SpringInterface(InterfaceElement):
    """
    Imperfect interface modelled as a distributed spring (quasi-static spring model).

    Stress is continuous and the displacement jumps by stress / K. In (p, v)::

        S = [[1, 0], [i omega C, 1]],   C = 1 / K  (compliance, m^3 / N)

    ``C = 0`` is a perfect bond; large ``C`` approaches a free surface (total
    reflection). A loss factor eta makes the stiffness complex, K (1 + i eta).
    Use it for interfacial voids / contact loss, kissing bonds, and the onset of
    delamination. The stiffness of a rough contact rises with pressure, so fit
    ``compliance`` with a ``CovariateSurrogate`` on pressure.

    Parameters
    ----------
    compliance : float
        Interfacial compliance 1 / K in m^3 / N. Default 0 (perfect bond).
    loss_factor : float
        Loss factor eta >= 0 of the interface stiffness. Default 0.
    """
    param_names = ("compliance", "loss_factor")

    def __init__(self, compliance=0.0, loss_factor=0.0):
        super().__init__(compliance=compliance, loss_factor=loss_factor)

    def state_matrix(self, omega, params, model):
        C = _col(params["compliance"]).to(model.cdtype) / (1 + 1j * _col(params["loss_factor"]))
        one = torch.ones_like(omega, dtype=model.cdtype)
        return (one, 0 * one, 1j * omega * C, one), None

    def fit_params(self):
        return {"compliance": FitParam(max(self.params["compliance"], 1e-18), 1e-18, 1e-8, transform="log", sparsity=1e-2),
                "loss_factor": FitParam(self.params["loss_factor"], 0.0, 2.0, fit=False)}


class MassSpringInterface(InterfaceElement):
    """
    Thin interphase layer modelled as a lumped mass and spring (long-wavelength limit).

    Half the areal mass on each side of the spring, so the element is symmetric::

        S = M(m/2) Sp(C) M(m/2) = [[1 - w^2 a C, i w a (2 - w^2 a C)], [i w C, 1 - w^2 a C]],  a = m / 2

    with ``M(a) = [[1, i w a], [0, 1]]`` (Newton's law for a thin mass) and
    ``Sp(C) = [[1, 0], [i w C, 1]]``. For a real thin layer m = rho d and C = d / M.
    Use it for a growing interphase (e.g. unstable SEI) or an adhesive film.

    Parameters
    ----------
    compliance : float
        Compliance C in m^3 / N. Default 0.
    areal_mass : float
        Areal mass m in kg / m^2. Default 0.
    loss_factor : float
        Loss factor of the spring. Default 0.
    """
    param_names = ("compliance", "areal_mass", "loss_factor")

    def __init__(self, compliance=0.0, areal_mass=0.0, loss_factor=0.0):
        super().__init__(compliance=compliance, areal_mass=areal_mass, loss_factor=loss_factor)

    def state_matrix(self, omega, params, model):
        C = _col(params["compliance"]).to(model.cdtype) / (1 + 1j * _col(params["loss_factor"]))
        a = _col(params["areal_mass"]).to(model.cdtype) / 2
        w = omega.to(model.cdtype)
        diag = 1 - w ** 2 * a * C
        return (diag, 1j * w * a * (2 - w ** 2 * a * C), 1j * w * C, diag), None

    def fit_params(self):
        return {"compliance": FitParam(max(self.params["compliance"], 1e-18), 1e-18, 1e-8, transform="log", sparsity=1e-2),
                "areal_mass": FitParam(max(self.params["areal_mass"], 1e-6), 1e-6, 10.0, transform="log", sparsity=1e-2),
                "loss_factor": FitParam(self.params["loss_factor"], 0.0, 2.0, fit=False)}


class GapInterface(InterfaceElement):
    """
    Thin gap (delamination, crack across the beam) filled with a fluid, e.g. air.

    Exact layer matrix of the fill with the growing factor exp(gamma d) taken out::

        S = exp(gamma d) * 1/2 [[1 + e, Z (1 - e)], [(1 - e) / Z, 1 + e]],   e = exp(-2 gamma d)

    i.e. ``W_gap P_gap W_gap^-1``. ``thickness = 0`` is a perfect bond.

    Parameters
    ----------
    thickness : float
        Gap thickness in m. Default 0.
    fill : Material or str, optional
        Fill material (name in ``MATERIALS`` or a ``Material``). Default ``'Air'``.
    """
    param_names = ("thickness",)

    def __init__(self, thickness=0.0, fill="Air"):
        super().__init__(thickness=thickness)
        self.fill = MATERIALS[fill] if isinstance(fill, str) else fill

    def __repr__(self):
        return f"GapInterface(thickness={self.params['thickness']:.3g}, fill={self.fill.name})"

    def state_matrix(self, omega, params, model):
        fill = self.fill
        f = omega / (2 * math.pi)
        props = {"sound_speed": model.as_tensor([fill.sound_speed]), "alpha0": model.as_tensor([fill.alpha0]),
                 "alpha_power": model.as_tensor([fill.alpha_power]), "f_ref": model.as_tensor([fill.f_ref]),
                 "density": model.as_tensor([fill.density])}
        gamma = model.propagation_exponents(f, props)[0]                  # (F,)
        gd = gamma * _col(params["thickness"]).to(model.cdtype)           # (..., F)
        e = torch.exp(-2 * gd)
        Z = fill.density * fill.sound_speed
        return ((1 + e) / 2, Z * (1 - e) / 2, (1 - e) / (2 * Z), (1 + e) / 2), gd

    def fit_params(self):
        return {"thickness": FitParam(max(self.params["thickness"], 1e-10), 1e-10, 1e-3, transform="log", sparsity=1e-2)}


class EffectiveMedium(Element):
    """
    Damage inside one layer (cracks, voids, porosity) as an effective medium.

    Empirical surrogate, applied to the layer's nominal properties::

        rho'   = (1 - phi) rho + phi rho_fill
        M'     = M (1 - phi)^p                       (M = rho c^2, power-law porosity relation)
        c'     = sqrt(M' / rho')
        alpha0' = alpha0 + scatter_alpha             (extra scattering loss at the layer's f_ref)

    The impedance Z' = rho' c' changes too, so the interface matrices on both sides of
    the layer change, not only its propagation. ``porosity = scatter_alpha = 0`` is the
    undamaged layer.

    Parameters
    ----------
    porosity : float
        Void / crack volume fraction phi (0-1). Default 0.
    scatter_alpha : float
        Additional attenuation in Np/m at the layer's ``f_ref``. Default 0.
    exponent : float, optional
        Exponent p of the modulus reduction (not fitted). Default 2.
    fill : Material or str, optional
        Material in the voids. Default ``'Air'``.
    """
    kind = "damage"
    param_names = ("porosity", "scatter_alpha")

    def __init__(self, porosity=0.0, scatter_alpha=0.0, exponent=2.0, fill="Air"):
        super().__init__(porosity=porosity, scatter_alpha=scatter_alpha)
        self.exponent = float(exponent)
        self.fill = MATERIALS[fill] if isinstance(fill, str) else fill

    def apply(self, props, params):
        """
        Damaged properties of one layer.

        Parameters
        ----------
        props : dict[str, torch.Tensor]
            Properties of the layer, each of batch shape (...,).
        params : dict[str, torch.Tensor]
            ``porosity`` and ``scatter_alpha``, each (...,).

        Returns
        -------
        dict[str, torch.Tensor]
            New ``density``, ``sound_speed`` and ``alpha0``.
        """
        phi = params["porosity"]
        rho = (1 - phi) * props["density"] + phi * self.fill.density
        M = props["density"] * props["sound_speed"] ** 2 * (1 - phi).clamp_min(1e-6) ** self.exponent
        return {"density": rho, "sound_speed": torch.sqrt(M / rho), "alpha0": props["alpha0"] + params["scatter_alpha"]}

    def fit_params(self):
        return {"porosity": FitParam(self.params["porosity"], 0.0, 0.6, sparsity=1e-2),
                "scatter_alpha": FitParam(self.params["scatter_alpha"], 0.0, 5000.0, sparsity=1e-2)}


def state_to_wave(s, z_left, z_right):
    """
    Convert a (p, v) state matrix into the wave-amplitude basis: G = W_left^-1 S W_right.

    Parameters
    ----------
    s : tuple[torch.Tensor]
        ``(s00, s01, s10, s11)``, each (..., F).
    z_left, z_right : torch.Tensor
        Impedances of the layers on either side, each (..., 1).

    Returns
    -------
    tuple[torch.Tensor]
        ``(g00, g01, g10, g11)``, each (..., F).
    """
    s00, s01, s10, s11 = s
    zl, zr = z_left.to(s00.dtype), z_right.to(s00.dtype)
    plus0, minus0 = s00 + s01 / zr, s00 - s01 / zr          # first row of S W_right
    plus1, minus1 = s10 + s11 / zr, s10 - s11 / zr          # second row
    return ((plus0 + zl * plus1) / 2, (minus0 + zl * minus1) / 2,
            (plus0 - zl * plus1) / 2, (minus0 - zl * minus1) / 2)
