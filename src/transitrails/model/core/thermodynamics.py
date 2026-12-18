# contrail_model/core/thermodynamics.py

"""
This module contains thermodynamic utility functions for the contrail model.
"""

import numpy as np

from . import constants as c


def sac_G(eta_overall, pressure, Q_fuel=None, EI_H2O=None):
    """Returns the Schmidt-Appleman mixing line slope G (Pa/K).

    G = EI_H2O c_p p / (epsilon Q (1 - eta)). Note the explicit pressure
    dependence: G is not a constant of the fuel or the engine, and a value
    quoted for one flight level does not carry to another.
    """
    Q_fuel = c.Q_FUEL if Q_fuel is None else Q_fuel
    EI_H2O = c.EI_H2O if EI_H2O is None else EI_H2O
    return (EI_H2O * c.CP_AIR * pressure) / (c.EPSILON * Q_fuel * (1.0 - eta_overall))


def exhaust_temperature(T_a, G, N_0, pressure, EI_H2O=None):
    """Returns the mixing line's exhaust-plane temperature T_e (K).

    T_e, G and N_0 are not independent: all three follow from the engine's
    energy balance, in which burning 1 kg of fuel releases Q(1 - eta) J of
    heat and EI_H2O kg of water vapour into N_0 kg of air.

        T_e - T_a = Q (1 - eta) / (N_0 c_p)
        G         = EI_H2O c_p p / (epsilon Q (1 - eta))

    Eliminating Q(1 - eta) leaves T_e - T_a = EI_H2O p / (epsilon G N_0),
    in which both c_p and the fuel's heat of combustion cancel.

    Note that it is the difference T_e - T_a that is physical, so at fixed
    G and N_0 the exhaust temperature tracks the ambient temperature. Holding
    T_e itself fixed across an ambient temperature sweep shrinks T_e - T_a as
    T_a rises, which shortens every plume timescale at the warm end of the
    sweep for no physical reason.
    pressure in Pa
    """
    EI_H2O = c.EI_H2O if EI_H2O is None else EI_H2O
    return T_a + EI_H2O * pressure / (c.EPSILON * G * N_0)


def overall_efficiency(G, pressure, Q_fuel=None, EI_H2O=None):
    """Returns the overall propulsive efficiency eta implied by G.

    Inverts sac_G. Useful as a sanity check on a G supplied by hand, since
    modern turbofans sit near 0.25-0.40 at cruise.
    """
    Q_fuel = c.Q_FUEL if Q_fuel is None else Q_fuel
    EI_H2O = c.EI_H2O if EI_H2O is None else EI_H2O
    return 1.0 - (EI_H2O * c.CP_AIR * pressure) / (c.EPSILON * G * Q_fuel)


def e_w_murphy_koop(T):
    """Returns the saturation vapour pressure above liquid water (Pa)."""
    A = 54.842763
    B = 6763.22
    C = 4.21
    D = 0.000367
    E = 0.0415
    F = 218.8
    G = 53.878
    H = 1331.22
    I = 9.44523
    J = 0.014025
    return np.exp(
        A
        - B / T
        - C * np.log(T)
        + D * T
        + np.tanh(E * (T - F)) * (G - H / T - I * np.log(T) + J * T)
    )


def p_i_0_murphy_koop(T):
    """Returns the saturation vapour pressure above ice (Pa)."""
    return np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)


def pressure_at_alt(z):
    """
    Returns the atmospheric pressure (Pa) at a given altitude z (m)
    based on the International Standard Atmosphere.

    This function correctly handles both single float and array-like inputs.
    """
    if np.isscalar(z):
        # Handle case where z is a single number (float)
        if z < 11000:
            return 101325 * (1 - 2.25577e-5 * z) ** 5.25589
        else:
            return 22632 * np.exp(-1.57689e-4 * (z - 11000))
    else:
        # Handle case where z is an array
        p = np.zeros_like(z, dtype=float)
        mask_low = z < 11000
        mask_high = ~mask_low
        p[mask_low] = 101325 * (1 - 2.25577e-5 * z[mask_low]) ** 5.25589
        p[mask_high] = 22632 * np.exp(-1.57689e-4 * (z[mask_high] - 11000))
        return p


def air_viscosity(T):
    """Calculates dynamic viscosity of air (eta) using Sutherland's formula (Pa*s)."""
    C = 120  # Sutherland's constant for air
    T_ref = 291.15  # Reference temperature in K
    mu_ref = 1.827e-5  # Reference viscosity in Pa*s
    return mu_ref * (T_ref + C) / (T + C) * (T / T_ref) ** 1.5
