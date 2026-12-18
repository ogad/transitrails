"""Schmidt-Appleman criterion (SAC) threshold temperature at ERA5 samples.

pycontrails' ``T_critical_sac`` solves Schumann (1996) eq. 11,

    T_LC = T_LM - (e_L(T_LM) - U e_L(T_LC)) / G,

in which ``U e_L(T)`` is the ambient vapour pressure, so U is the relative
humidity over *liquid water* (pycontrails' own SAC and Cocip models pass
``thermo.rh``, which is liquid). Our met files carry ERA5 q and T, and the
scripts derive RHi from them, so RHi must be converted before the call.

Until December 2026 the scripts passed RHi directly. That makes T_SAC 0.5-3 K
too warm (more so in humid air) and moves ~4.5 % of flights into "SAC
satisfied". ``t_crit_sac`` is the corrected threshold; it agrees with the exact
tangent construction in ``paper.tsubl_heatmap.contrail_forms`` to 0.1 % of
flights. ``t_crit_sac_as_sampled`` reproduces the old threshold, which the
hand-labelled stratified samples were drawn on: use it only to rebuild those
sampling strata (design weights), never for analysis.
"""
import numpy as np
from pycontrails.models.sac import T_critical_sac, T_sat_liquid
from pycontrails.physics import thermo

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

ETA = 0.3  # overall propulsion efficiency
EI_H2O = 1.23  # kg water per kg fuel
Q_FUEL = 43.2e6  # J per kg fuel
CP_AIR = 1004.0  # J kg-1 K-1
EPS = 0.622  # M_w / M_air


def mixing_gradient(p, eta=ETA):
    """Mixing-line gradient G (Pa K-1) at pressure p (Pa), Schumann (1996)."""
    return EI_H2O * CP_AIR * np.asarray(p, float) / (EPS * Q_FUEL * (1 - eta))


def rh_liquid(t, rhi):
    """Relative humidity over liquid water, from RHi (Murphy and Koop, 2005).

    The liquid saturation pressure is pycontrails' (Sonntag), the one
    ``T_critical_sac`` uses internally, so ``U e_L(T)`` is exactly the ambient
    vapour pressure ``RHi e_i(T)``."""
    t = np.asarray(t, float)
    return np.asarray(rhi, float) * p_i_0_murphy_koop(t) / thermo.e_sat_liquid(t)


def _t_crit(u, g):
    u, g = np.broadcast_arrays(np.asarray(u, float), np.asarray(g, float))
    shape = u.shape
    u, g = u.ravel().copy(), g.ravel().copy()  # pycontrails needs writable 1-d arrays
    out = T_critical_sac(T_sat_liquid(g), u, g).reshape(shape)
    return out[()] if out.ndim == 0 else out


def t_crit_sac(t, rhi, p=None, eta=ETA, G=None):
    """SAC threshold temperature (K): a contrail forms where t < t_crit_sac.

    t (K), rhi (fraction, over ice), p (Pa). G (Pa K-1) overrides the gradient
    computed from p and eta."""
    g = mixing_gradient(p, eta) if G is None else G
    return _t_crit(rh_liquid(t, rhi), g)


def t_crit_sac_as_sampled(t, rhi, p, eta=ETA):
    """The *incorrect* threshold the labelling strata were drawn on (RHi passed
    as if it were liquid RH). Only for reproducing those strata."""
    return _t_crit(rhi, mixing_gradient(p, eta))
