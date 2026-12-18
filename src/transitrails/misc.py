"""Saturation vapour pressures copied from arguslib.misc.thermo, so that the analysis
of the deposited data runs without arguslib, which is needed only with flight data."""
import numpy as np


def psat_liq(T):
    """Saturation vapour pressure over liquid water (Pa), T in K."""
    return 100 * np.exp(
        -6096.9386 / T
        + 16.635794
        - 0.02711198 * T
        + 1.673953e-5 * T**2
        + 2.433502 * np.log(T)
    )


def psat_ice(T):
    """Saturation vapour pressure over ice (Pa), T in K."""
    return 100 * np.exp(
        -6024.5282 / T
        + 24.7219
        + 0.010613868 * T
        - 1.3198825e-5 * T**2
        - 0.49382577 * np.log(T)
    )
