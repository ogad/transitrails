# contrail_model/core/microphysics.py

"""
This module handles aerosol microphysics calculations.
"""

import numpy as np
import xarray as xr
from scipy import interpolate
from scipy.special import erf
from importlib import resources # <-- Keep this import

# --- Data Loading ---
_da_kappa = None
_Dd_kappa = None

def load_data(file_path):
    """Loads the kappa-koehler data from a specific file path."""
    global _da_kappa, _Dd_kappa
    try:
        _da_kappa = xr.open_dataarray(file_path)
        _da_kappa = _da_kappa.load() # Eagerly load data into memory
        _Dd_kappa = _da_kappa.Dry_Particle_Diameter.values
        print("Kappa-Köhler data loaded successfully.")
    except FileNotFoundError:
        print(f"Warning: Kappa-Köhler data file not found at {file_path}. `r_act` will not work.")
        _da_kappa = None
        _Dd_kappa = None
        
        
# --- Core Functions ---
def cumulative_gaussian(Dp, Nt0, Dp_mean0, sigma_g0):
    """Returns cumulative number concentration for a lognormal size distribution."""
    # This calculates the number of particles LARGER than Dp.
    return Nt0 * (0.5 - 0.5 * erf((np.log(Dp) - np.log(Dp_mean0)) / (np.sqrt(2) * np.log(sigma_g0))))

def r_act_from_sw(kappa_mode, s_w, T):
    """
    Calculates critical activation radii from water supersaturation.
    NOTE: This function is a major performance bottleneck due to the loop.
    """
    if _da_kappa is None:
        raise RuntimeError("Kappa-Köhler data has not been loaded. Call microphysics.load_kappa_data(path).")

    # Interpolate Sc(Dd) for the given kappa and array of temperatures
    db = _da_kappa.interp(Kappa=kappa_mode, Temperature=T)

    d_act_interp = []
    # Loop over each temperature and its corresponding supersaturation
    for index, subarray_Sc_vs_Dd in enumerate(db.T):
        f = interpolate.interp1d(subarray_Sc_vs_Dd, _Dd_kappa, fill_value='extrapolate', bounds_error=False)
        interpolated_y = f(s_w[index] + 1)
        d_act_interp.append(interpolated_y)

    # Return activation radius (d/2)
    return np.array(d_act_interp) / 2