"""
This module contains physical and model-specific constants.
"""

from pathlib import Path

import numpy as np
from .thermodynamics import pressure_at_alt

# Kappa-Koehler lookup table shipped with the package
KAPPA_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "x_array_kappa_koehler.nc"

# --- Physical Constants ---
K_B = 1.38e-23  # Boltzmann's constant / J/K
NU_WATER = (18.0e-3 / 6.022e23) / 1000  # volume of a water molecule / m^3
R_GAS = 8.3145  # Universal gas constant / J/(mol*K)
RHO_ICE = 917.0  # Density of ice / kg/m^3
NU_ICE = (18.0e-3 / 6.022e23) / RHO_ICE  # volume of a water molecule in ice / m^3
# Radius gain of a droplet that freezes with its mass conserved (ice is less
# dense than liquid water): (rho_water / rho_ice)**(1/3), ~1.029.
FREEZE_RADIUS_FACTOR = (1000.0 / RHO_ICE) ** (1 / 3)
G_ACCEL = 9.81  # Gravitational acceleration / m/s^2

# --- Thermodynamics ---
CP_AIR = 1004.0  # J/(kg K)
GAMMA_DRY = 9.8e-3  # K/m (Dry Adiabatic Lapse Rate)
EPSILON = 0.622  # ratio of molar masses of water and dry air

# --- Fuel Properties (Jet A) ---
Q_FUEL = 43.0e6  # J/kg # specific combustion heat
EI_H2O = 1.23  # kg/kg # water vapour emission index

# --- Model Constants ---
APPROX_HOM_FR_TEMP = 231.0  # Approximate homogeneous freezing temperature / K

# --- Aircraft Profiles - for vortex phase only ---
# Defines the initial circulation (Gamma_0) and vortex timescale (tau)
# w_0 is calculated from Mass/Span/Speed.
aircraft_profiles = {
    "B737": {"mass": 70000, "span": 35.8, "speed": 230.0, "tau_vortex": 180.0},
    "A350": {"mass": 210000, "span": 64.75, "speed": 240.0, "tau_vortex": 200.0},
    "generic": {"mass": 100000, "span": 50.0, "speed": 240.0, "tau_vortex": 180.0},
}


# --- Baseline Parameters for a Simulation ---
# These can be used as a default starting point for a simulation run.
baseline_params = {
    # --- Particle Modes ---
    "particle_modes": {
        "nvPM": {
            "kappa": 0.005,
            "GMR": 17.5e-9,
            "GSD": 2.0,
            "EI": 1e16,
            "sort": "nvPM",
        },  # non-volatile PM, main contrail formers
        "vPM": {
            "kappa": 0.5,
            "GMR": 1.25e-9,
            "GSD": 1.3,
            "EI": 1e17,
            "sort": "vPM",
        },  # these only activate at very high supersaturations, so don't usually get involved unless nvPM_EI is low.
        "ambient": {
            "kappa": 0.5,
            "GMR": 15e-9,
            "GSD": 2.2,
            "n_init": 600e6,
            "sort": "ambient",
        },  # these don't normally get to play.
    },
    "kappa_data_path": str(KAPPA_DATA_PATH),
    # --- Dilution profile ---
    "mixing_model": "hybrid",  # 'single_stage', 'hybrid
    "beta": 0.9,  # this has a huge effect on the timescales (as you might expect). values between 0.8 and 1.2 are reasonable. Karcher 2015 uses 0.9 as standard. Gives .7-6s timescales for my baseline params so it could make the whole thing a bit of a non starter.
    "tau_m": 0.01,  # s # TODO: Karcher calculates this from the jet radius, but the jet radius seems to be different from d0. Think that's to do with the core/bypass ratio. Core diameter is maybe between 0.15 and 0.5 of d0.
    # --- Fuel properties ---
    # Weakly uncertain: Jet A is tightly specified, and EI_H2O is set by the
    # fuel's hydrogen content. High-hydrogen SAFs sit a little above both.
    "Q_fuel": 43.0e6,  # J/kg # specific combustion heat
    "EI_H2O": 1.23,  # kg/kg # water vapour emission index
    # --- Engine / operating point ---
    # These two carry the bulk of the engine-side uncertainty, and between them
    # they determine G and T_e. Sampling this pair keeps every draw a physically
    # realisable engine, which sampling (G, T_e) directly does not: both derive
    # from the same Q(1-eta), so perturbing them independently is incoherent -
    # and doing so overstates the eta uncertainty on plume timescales roughly
    # fivefold, with the wrong sign.
    #
    # Once they are derived consistently, both axes turn out to be weak on the
    # timescales. eta_overall raises G but lowers T_e - T_a, which nearly cancel
    # (about 5% on the sublimation time across 0.25-0.40, against 30% on peak
    # optical depth). N_0 cancels out of the Schumann branch exactly, since
    # t goes as (N_0 (T_e - T_a))**1.25 while T_e - T_a goes as 1/N_0, so it acts
    # only on the jet-phase timing and on the number concentration.
    "eta_overall": 0.3,  # overall engine efficiency. 0.25-0.40 across engine generations and thrust settings; 0.3 is the value stated in the papers (and gives G = 1.64 Pa/K at 250 hPa, the value once hard-coded). Was 0.355 until 2026-12-01, back-solved from G = 1.64 at 10920 m.
    "N_0": 60,  # air-to-fuel mass ratio at the reference exhaust state. Values 50-70 quoted by K15. Also sets the number concentration directly, through the number of activated particles.
    # --- Mixing line / ambient conditions ---
    "G": None,  # Pa/K # Schmidt-Appleman mixing line slope. Left as None it is derived from eta_overall and the pressure via therm.sac_G; Schumann '96 gives G = EI_H2O * c_p * p / (epsilon * Q * (1-eta)), typical values 1.5-1.8. Note G is proportional to pressure, so a value quoted at one flight level does not carry to another - overriding it with a constant while sweeping height is an error the model cannot catch for you. Set explicitly only when you have a G you trust more than eta_overall; the implied efficiency is then back-filled into eta_overall.
    "T_e": None,  # K # Exhaust-plane temperature, i.e. the starting point of the mixing line. Left as None it is derived from G, N_0 and the pressure via therm.exhaust_temperature, which is the recommended usage: T_e, G and N_0 all follow from the same engine energy balance, so only two of the three can be set independently. T_e is the worst of the three to pin by hand - it has no direct literature anchor, and plume timescales go as (T_e - T_a)**(1/beta), which is the strongest dependence of any parameter here. Set it explicitly only to reproduce an older run.
    "T_a": 220,  # K
    "RHi_a": 0.1,
    "pressure": 26436,  # Pa - about 10km
    # --- Simulation kinetics and geometry ---
    "d0": 2.0,  # m # plume diameter at the exhaust plane, i.e. where D = 1 and T = T_e. The plume diameter thereafter is d0 * sqrt(rho_e / (D * rho)), since D is a mass mixing ratio and the plume is still warmer (less dense) than ambient while it dilutes. This sets the overall scale of the optical depth, so it also sets where tau crosses the visibility threshold - see the note on tau normalisation below.
    "t_vortex_start": 30.0,  # s # time to start of vortex phase. Karcher '17 uses 20s
    "aircraft_type": "generic",  # key into aircraft_profiles; vortex phase only
    "eta": 1.0,  # 1.0 = All secondary (Jet Phase only). 0.2 = 80% trapped in vortex. NB. this is the vortex partition fraction, not the engine efficiency - see eta_overall above.
}


# --- Abandoned / deprecated parameters ---
# 'T_grid': np.logspace(-3, np.log10(50), 4000) +220,  # K, Now done by default using this design philosophy but using the T_a instead of 220K.
# equation: tau_m = r0 * sqrt(2/epsilon) / U where U is the jet velocity (350-450 m/s) and epsilon is the turbulent diffusivity, 0.0285.
# tau_m extreme is range between 0.003 (450m/s and 0.3m r0) and 0.02s (350m/s and 0.9m r0)
# 'lapse_rate': 0.0065, # K/m # Not used.
# These two are disabled:
# 'enable_sedimentation': False,
# 'variable_number_concentration': False,
