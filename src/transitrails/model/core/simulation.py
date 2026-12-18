# contrail_model/core/simulation.py

"""
The core contrail simulation model, containing the main classes for running
the simulation logic.
"""

import warnings

import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.interpolate import interp1d
import miepython as mie
from scipy.special import erfcx

from . import constants as c
from . import thermodynamics as therm
from . import microphysics as micro
from ..results import SimulationResults


class ContrailMixing:
    """Calculates thermodynamic properties along the contrail mixing line."""

    def __init__(
        self,
        T_grid,
        G,
        T_a,
        T_e,
        tau_m,
        beta,
        N_0,
        pressure,
        RHi_a,
        mixing_model,
    ):
        self.T = T_grid
        self.G = G
        self.T_a = T_a
        self.T_e = T_e
        self.tau_m = tau_m
        self.beta = beta
        self.N_0 = N_0
        self.pressure = pressure
        self.RHi_a = RHi_a
        self.mixing_model = mixing_model

        self._t = None
        self._t = self.t()
        self.p_wa = therm.p_i_0_murphy_koop(self.T_a) * self.RHi_a
        self._p_mw_vals = self.p_wa + self.G * (self.T - self.T_a)
        self._ew_vals = therm.e_w_murphy_koop(self.T)
        self.S_mw = self._p_mw_vals / self._ew_vals
        self.s_w = self.S_mw - 1

        self.D, self.omega = self._calculate_mixing_dynamics()
        self.P_w = self.saturation_production_rate()
        self.air_density = self.mean_air_density()

    def t(self):
        """Calculate plume age corresponding to the temperature grid."""
        if self._t is not None:
            return self._t

        if self.mixing_model == "three_stage":
            print(
                "Three-stage mixing model does not have an analytical t(T) relation.\nUsing the single-stage approximation instead... This is certainly wrong."
            )
        elif self.mixing_model == "hybrid":
            # start with karcher single-stage relation
            t_karcher = self.tau_m * ((self.T_e - self.T_a) / (self.T - self.T_a)) ** (
                1 / self.beta
            )
            # and the a schumann time
            beta_schumann = 0.8

            if self.beta <= beta_schumann:
                print(
                    "Beta must be greater than 0.8 for hybrid mixing model to transition to Schumann regime. Using single-stage Karcher relation only."
                )
                return t_karcher

            t_transition = (7000 * self.tau_m**self.beta / self.N_0) ** (
                1 / (self.beta - 0.8)
            )

            T_transition = (
                self.T_a
                + (self.T_e - self.T_a) * (self.tau_m / t_transition) ** self.beta
            )

            # t_schumann is equal to t_karcher at T_transition
            # then we mix between air at T_e and T_transition

            t_schumann = (
                (self.N_0 / 7000) * (self.T_e - self.T_a) / (self.T - self.T_a)
            ) ** (1 / beta_schumann)

            # At early times, we're using karcher, later schumann.
            t_final = np.where(t_karcher < t_transition, t_karcher, t_schumann)
            return t_final

        with np.errstate(divide="ignore"):
            return self.tau_m * ((self.T_e - self.T_a) / (self.T - self.T_a)) ** (
                1 / self.beta
            )

    @property
    def p_me(self):
        return self.p_wa + self.G * (self.T_e - self.T_a)

    def _calculate_mixing_dynamics(self):
        """Calculates D and omega based on the selected mixing model."""
        t = self.t()
        valid_t_mask = (t > self.tau_m) & np.isfinite(t)
        t_valid = t[valid_t_mask]

        D_final = np.full_like(t, 1.0)
        omega_final = np.zeros_like(t)

        if self.mixing_model == "three_stage":
            t1, t2, Cv, m, n = 8.0, 66.0, 3.0, 2.0, 50.0
            omega_new = np.zeros_like(t_valid)
            jet_mask = t_valid <= t1
            vortex_mask = (t_valid > t1) & (t_valid <= t2)
            dispersion_mask = t_valid > t2

            omega_new[jet_mask] = self.beta / t_valid[jet_mask]
            omega_at_t1 = self.beta / t1
            omega_new[vortex_mask] = omega_at_t1 / (
                1 + Cv * omega_at_t1 * (t_valid[vortex_mask] - t1)
            )
            omega_at_t2 = omega_at_t1 / (1 + Cv * omega_at_t1 * (t2 - t1))
            Cd_t = 1.0 / (1 + m * np.exp(-(t_valid[dispersion_mask] - t2) / (n * t2)))
            omega_new[dispersion_mask] = omega_at_t2 / (
                1 + Cd_t * omega_at_t2 * (t_valid[dispersion_mask] - t2)
            )

            sort_indices = np.argsort(t_valid)
            integral_omega = cumulative_trapezoid(
                omega_new[sort_indices], t_valid[sort_indices], initial=0
            )
            D_new_sorted = np.exp(-integral_omega)

            D_final[valid_t_mask] = D_new_sorted[np.argsort(sort_indices)]
            omega_final[valid_t_mask] = omega_new
        elif self.mixing_model == "schumann_98":
            
            t0 = 1.0  # Time constant (1 second)
            beta_schumann = 0.8

            # D = 1/N
            N_schumann = 7000.0 * (t_valid / t0) ** beta_schumann
            # D_new = 1.0 / N_schumann
            D_new = self._get_schumann_d(t_valid)   # = N_0 / (7000 t^0.8) = 1/N

            # omega = beta / t
            omega_new = beta_schumann / t_valid

            # Apply the results to the masked array
            D_final[valid_t_mask] = D_new
            omega_final[valid_t_mask] = omega_new

        elif self.mixing_model == "hybrid":
            # start with karcher single-stage relation
            D_karcher = (self.tau_m / t_valid) ** self.beta
            omega_karcher = self.beta / t_valid
            # and the a schumann D
            D_schumann = self._get_schumann_d(t_valid)
            beta_schumann = 0.8
            omega_schumann = beta_schumann / t_valid

            # dilution factor: factor that is still exhaust at time t.
            # At early times, use karcher, in the core of the jet which contains *more exhuast* (i.e. D_karcher > D_schumann.)
            D_final[valid_t_mask] = np.where(
                D_karcher > D_schumann, D_karcher, D_schumann
            )
            omega_final[valid_t_mask] = np.where(
                D_karcher > D_schumann, omega_karcher, omega_schumann
            )
        else:  # 'single_stage' model
            D_final[valid_t_mask] = (self.tau_m / t_valid) ** self.beta
            omega_final[valid_t_mask] = self.beta / t_valid

        return D_final, omega_final

    def cooling_rate(self):
        """Calculates the plume cooling rate: dT/dt = -omega * (T - T_a)."""
        return -self.omega * (self.T - self.T_a)

    def cooling_rate_fromtemp(self, T):
        """Returns the cooling rate at a specific temperature T via interpolation."""
        interp = interp1d(self.T, self.cooling_rate(), bounds_error=False, fill_value=0)
        return interp(T)

    def saturation_production_rate(self):
        """Returns the water supersaturation production rate in the absence of particles."""
        d_S_mw_dT = np.gradient(self.S_mw, self.T)
        return d_S_mw_dT * self.cooling_rate()

    def air_density_at_temp(self, T):
        """Returns the plume air density (kg/m^3) at temperature T.

        The plume is assumed to stay at the ambient pressure of its flight
        level, so density varies only through temperature.
        """
        return (self.pressure * 28.96e-3) / (c.R_GAS * T)

    def mean_air_density(self):
        """Returns the mean air density in the contrail (kg/m^3)."""
        return self.air_density_at_temp(self.T)

    @property
    def rho_e(self):
        """Plume air density at the exhaust plane, where D = 1 and T = T_e."""
        return self.air_density_at_temp(self.T_e)

    @property
    def T_x_index(self):
        """Index of Schmidt-Appleman threshold temperature."""
        try:
            T_x_root = fsolve(
                lambda T: (self.p_wa + self.G * (T - self.T_a))
                - therm.e_w_murphy_koop(T),
                x0=self.T_e,
            )[0]
            candidate_index = np.argmin(np.abs(self.T - T_x_root))
            if T_x_root < self.T_a:
                return np.nan
            return candidate_index
        except:
            return np.nan

    @property
    def T_subsat_index(self):
        """Index where mixing line drops below ice saturation."""
        try:
            T_sub_root = fsolve(
                lambda T: (self.p_wa + self.G * (T - self.T_a))
                - therm.p_i_0_murphy_koop(T),
                x0=self.T_a,
            )[-1]
            candidate_index = np.argmin(np.abs(self.T - T_sub_root))
            if T_sub_root < self.T_a or self.S_mw[candidate_index + 1] > 1:
                return np.nan
            return candidate_index
        except:
            return np.nan

    @property
    def t_mixing_line_subsat(self):
        """Returns the time at which the mixing line crosses the ice saturation curve."""
        if np.isnan(self.T_subsat_index):
            return np.nan
        return self.t()[self.T_subsat_index]

    @property
    def T_hom_index(self):
        """Index of homogeneous freezing temperature."""
        try:
            candidate_index = np.argmin(np.abs(self.T - c.APPROX_HOM_FR_TEMP))
            if c.APPROX_HOM_FR_TEMP < self.T_a:
                return np.nan
            if (
                therm.p_i_0_murphy_koop(c.APPROX_HOM_FR_TEMP)
                > self._p_mw_vals[candidate_index]
            ):
                return np.nan
            return candidate_index
        except:
            return np.nan

    @property
    def T_n_index(self):
        """Index corresponding to the maximum plume supersaturation."""
        return np.nanargmax(self.S_mw)

    @classmethod
    def basic_mixing_line(
        cls,
        T_a,
        p_wa,
        G=1.65,
        T_e=600.0,
        tau_m=0.01,
        beta=0.9,
        N_0=60,
        pressure=101325,
    ):
        """Creates a basic ContrailMixing instance with default parameters."""
        T_grid = np.logspace(-3, np.log10(100), 14000) + T_a
        RHi_a = p_wa / therm.p_i_0_murphy_koop(T_a)
        return cls(T_grid, G, T_a, T_e, tau_m, beta, N_0, pressure, RHi_a)

    def _get_schumann_d(self, t):
        """Calculates the Dilution Factor D from the raw Schumann profile."""
        beta_schumann = 0.8
        t0 = 1.0  # Reference time (1 second)
        N1_schumann = 7000.0  # Dilution ratio N at t=1s

        # D_raw = 1 / N_schumann.
        # This profile is only scaled by the empirical N1_schumann factor.
        with np.errstate(divide="ignore", invalid="ignore"):
            D_raw = (self.N_0 / N1_schumann) * (t / t0) ** (-beta_schumann)
        return D_raw


class ParticleMode:
    """Represents a single mode of aerosol particles."""

    def __init__(
        self, contrail_mixing, kappa, GMR, GSD, EI=None, n_init=None, sort=None
    ):
        self.cm = contrail_mixing
        self.kappa = kappa
        self.GMR = GMR
        self.GSD = GSD
        self.EI = EI
        self.n_init = n_init
        self.sort = sort
        self.n_present = self._calculate_n_present()
        self.r_act = self._calculate_r_act()
        self.n_available = self._calculate_n_available()

    def _calculate_n_present(self):
        """Returns the number of particles of a given mode present in the plume."""
        if self.n_init is None:  # includes dilution factor D
            return self.cm.air_density * self.EI * self.cm.D / self.cm.N_0
        else:
            return self.cm.T_a / self.cm.T * (1 - self.cm.D) * self.n_init

    def _calculate_r_act(self):
        """Calculates activation radius for this mode."""
        return micro.r_act_from_sw(self.kappa, self.cm.s_w, self.cm.T)

    def _calculate_n_available(self):
        """Returns the number of particles of a given mode that can be activated."""
        return micro.cumulative_gaussian(
            2 * self.r_act, self.n_present, self.GMR * 2, self.GSD
        )


class ContrailSimulation:
    """Manages and runs a full contrail formation simulation."""

    def __init__(self, params={}, **kwargs):
        params = {**params, **kwargs}

        params = c.baseline_params.copy() | params

        particle_mode_names = params["particle_modes"].keys()
        for mode_name in particle_mode_names:
            mode_params = {
                k.removeprefix(f"{mode_name}_"): v
                for k, v in params.items()
                if k.startswith(f"{mode_name}_")
            }
            params["particle_modes"][mode_name] = (
                params["particle_modes"][mode_name] | mode_params
            )

        if params["mixing_model"] == "schumann_98":
            print("Using Schumann 1998 mixing model -- overriding the beta parameter.")
            params["beta"] = 0.8

        params["G"], params["T_e"], params["eta_overall"] = (
            self._resolve_engine_parameters(params)
        )

        self.params = params
        self.T = params.get("T_grid", None)
        self.d0 = params["d0"]
        self.enable_sedimentation = params.get("enable_sedimentation", False)

        if micro._da_kappa is None:
            micro.load_data(params["kappa_data_path"])

        if self.T is None:
            self.T = np.logspace(-3, np.log10(100), 7000) + params["T_a"]

        self.mixing = ContrailMixing(
            T_grid=self.T,
            G=params["G"],
            T_a=params["T_a"],
            T_e=params["T_e"],
            tau_m=params["tau_m"],
            beta=params["beta"],
            N_0=params["N_0"],
            pressure=params["pressure"],
            RHi_a=params["RHi_a"],
            mixing_model=params.get("mixing_model", "single_stage"),
        )

        self.particle_modes = {
            name: ParticleMode(self.mixing, **props)
            for name, props in params["particle_modes"].items()
        }

        ac_type = self.params.get("aircraft_type", "generic")
        self.ac_props = c.aircraft_profiles.get(ac_type, c.aircraft_profiles["generic"])

        # Initialize result attributes to be populated by run()
        self._reset_results()

    # def run(self, growth_phases=True):
    #     """
    #     Master execution method.
    #     1. Runs the existing Jet Phase (Mixing Line).
    #     2. If applicable, extends it with the Vortex Phase.
    #     """
    #     # 1. Run your EXISTING logic (Renamed)
    #     jet_results = self.run_jet_phase(growth_phases=growth_phases)

    #     # If we didn't run growth phases, or user wants Jet Phase only (eta=1)
    #     # we return immediately.
    #     eta = self.params.get('eta', 1.0)

    #     if not growth_phases or eta >= 0.99 or not self.has_been_run:
    #         return jet_results

    #     # 2. Run the Vortex Extension
    #     return self.run_vortex_phase(jet_results)

    def run(self, growth_phases=True):
        """
        Runs the full microphysical simulation for the Jet Phase.
        (Previously named 'run')
        """
        self._reset_results()
        contrail_formation_possible = not np.isnan(self.mixing.T_x_index)

        mix_rh = self.params.get("mix_rh", False)

        # --- Activation-Relaxation Calculation (Kärcher Theory) ---
        total_activated = sum(p.n_available for p in self.particle_modes.values())
        try:
            self.total_activated = np.where(
                (self.T < self.T[np.nanargmax(total_activated)])
                & ~np.isnan(total_activated),
                np.nanmax(total_activated),
                total_activated,
            )
        except ValueError:
            self.total_activated = total_activated
        weighted_sum_r_act = sum(
            p.n_available * p.r_act for p in self.particle_modes.values()
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            r_act_total_mean = weighted_sum_r_act / self.total_activated
            ln_n_w = np.log(self.total_activated)
            # d_ln_n_w_d_s_w = np.gradient(ln_n_w, self.mixing.s_w)
            # d_ln_n_w_d_s_w = np.where(np.isclose(d_ln_n_w_d_s_w, 0), 0, d_ln_n_w_d_s_w)
            # tau_act = 1 / (self.mixing.P_w * d_ln_n_w_d_s_w)
            d_ln_n_w_dT = np.gradient(ln_n_w, self.T)
            d_ln_n_w_dt = self.mixing.cooling_rate() * d_ln_n_w_dT
            # Zero the rate, not the gradient: cooling_rate < 0, so (-ve) * (+0) = -0
            # would give tau_act = -inf (and NaN kappa) wherever nothing is activating.
            d_ln_n_w_dt = np.where(np.isclose(d_ln_n_w_dT, 0), 0.0, d_ln_n_w_dt)
            tau_act = 1 / d_ln_n_w_dt
            # This breaks down at the point where "total activated" begins to decrease.
            # But once activated, it shouldn't really decrease, so maybe we can adjust total activated to be non-decreasing?

        v_thermal = np.sqrt((8 * c.R_GAS * self.T) / (np.pi * 18.0e-3))

        n_w_sat = therm.e_w_murphy_koop(self.T) / (c.K_B * self.T)
        b_1 = (c.NU_WATER * v_thermal * self.mixing.s_w * n_w_sat) / 4

        ambient_pressure = self.mixing.pressure
        D_water = 0.211 * (self.T / 273.15) ** 1.94 * (101325 / ambient_pressure) * 1e-4
        b_2 = v_thermal / (4 * D_water)
        delta = b_2 * r_act_total_mean

        with np.errstate(divide="ignore", invalid="ignore"):
            tau_g = (1 + delta) / (b_1 / r_act_total_mean)
            kappa = (2 * delta) / (1 + delta) * tau_act / tau_g

        self.kappa = np.nan_to_num(kappa, posinf=1e20)
        self.r_act = r_act_total_mean

        #  nb. this calculation for R_w is not from Karcher 2015, but is a more exact solution from previous work.
        # f_kappa = (
            # np.sqrt(np.pi * self.kappa)
            # * np.exp(1 / self.kappa)
            # * erfc(1 / np.sqrt(self.kappa))
        # )
        f_kappa = np.sqrt(np.pi * self.kappa) * erfcx(1 / np.sqrt(self.kappa))
        term1 = (4 * np.pi) / (c.NU_WATER * n_w_sat)
        term2 = b_1 / (b_2**2)
        term3 = (delta**2) / (1 + delta)
        term4 = (
            1
            - 1 / (delta**2)
            + 1 / (delta**2) * (((1 + delta) ** 2) / 2 + 1 / self.kappa) * f_kappa
        )
        R_w = term1 * term2 * term3 * term4

        with np.errstate(divide="ignore", invalid="ignore"):
            self.n_2_w = self.mixing.P_w / R_w
            # self.n_2_w = np.nan_to_num(self.n_2_w, posinf=1e20) # this sets "nan" to 0 for

        # --- Find Formation Point ---
        if contrail_formation_possible:
            diff = self.total_activated - self.n_2_w
            signs = np.sign(diff)
            sign_flips = np.diff(signs)
            # Find first intersection where T is below the Schmidt-Appleman threshold

            # possible_indices = np.where(
            #     (sign_flips < 0) & (self.T[1:] < self.T[self.mixing.T_x_index])
            # )[0]

            possible_indices = np.where(
                (sign_flips < 0) & (self.T[1:] < self.T[self.mixing.T_x_index])
            )[0]
            if len(possible_indices) > 0:
                self.n_0_index = possible_indices[-1] + 1
                # self.n_0_index = possible_indices[0] + 1
                n_0 = self.total_activated[self.n_0_index]
                self.AEIi = (n_0 * self.mixing.N_0) / (
                    self.mixing.D[self.n_0_index]
                    * self.mixing.air_density[self.n_0_index]
                )
                self.max_supersat = self.mixing.s_w[self.n_0_index]

        self.has_been_run = True  # Mark as run before growth calcs

        # Check if we should proceed to growth
        if not growth_phases or np.isnan(self.n_0_index):
            return SimulationResults(self)

        # --- PHASE CONTROL ---
        # Determine how long the Jet Phase should run
        eta = self.params.get("eta", 1.0)
        t_vortex_start = self.params.get("t_vortex_start", 40.0)

        # Calculate t_formation to ensure we don't request negative duration
        t_formation = self.mixing.t()[self.n_0_index]

        if eta < 0.99 and t_vortex_start > t_formation:
            # VORTEX MODE: Run Jet Phase ONLY until vortex onset
            jet_duration = t_vortex_start - t_formation
            self._run_growth_phases(duration_override=jet_duration, mix_rh=mix_rh)

            # Then Run Vortex Phase (which appends to the results)
            self.run_vortex_phase()
        else:
            # STANDARD MODE: Run for full duration (10,000s)
            self._run_growth_phases(duration_override=10000.0, mix_rh=mix_rh)

        # Finally, wrap the results.
        # Since we modified self.ice_growth_results in place, this object will contain full history.
        res = SimulationResults(self)
        res.optical_depth_results = self.calculate_optical_depth()

        return res

    # Overall efficiency is the product of thermal and propulsive efficiency,
    # which caps the best current turbofans near 0.45 at cruise. Values outside
    # this band almost always mean a G was quoted for a different flight level.
    PLAUSIBLE_ETA = (0.20, 0.45)

    @classmethod
    def _resolve_engine_parameters(cls, params):
        """Returns (G, T_e, eta_overall), deriving each unless set explicitly.

        G and T_e both follow from the same engine energy balance, so neither is
        independent of eta_overall and N_0:

            G         = EI_H2O c_p p / (epsilon Q (1 - eta))
            T_e - T_a = EI_H2O p / (epsilon G N_0)

        Sampling (eta_overall, N_0) therefore keeps every draw a realisable
        engine, which sampling (G, T_e) does not.

        An explicitly supplied G is taken as authoritative and the efficiency it
        implies is returned in place of eta_overall, so the two never disagree
        silently. T_e is always derived from whichever G is actually in use.
        """
        fuel = dict(Q_fuel=params["Q_fuel"], EI_H2O=params["EI_H2O"])
        eta_overall, pressure = params["eta_overall"], params["pressure"]

        G = params.get("G")
        if G is None:
            G = therm.sac_G(eta_overall, pressure, **fuel)
        else:
            eta_overall = therm.overall_efficiency(G, pressure, **fuel)
            lo, hi = cls.PLAUSIBLE_ETA
            if not lo <= eta_overall <= hi:
                warnings.warn(
                    f"G = {G} at {pressure:.0f} Pa implies an overall engine efficiency "
                    f"of {eta_overall:.3f}, outside the plausible range {lo}-{hi}. "
                    f"G is proportional to pressure, so this usually means G was "
                    f"quoted for a different flight level; the self-consistent value "
                    f"here is {therm.sac_G(params['eta_overall'], pressure, **fuel):.3f}.",
                    stacklevel=3,
                )

        T_e_implied = therm.exhaust_temperature(
            params["T_a"], G, params["N_0"], pressure, EI_H2O=params["EI_H2O"]
        )
        T_e = params.get("T_e")
        if T_e is None:
            T_e = T_e_implied
        elif not np.isclose(T_e, T_e_implied, rtol=0.02):
            # Plume timescales go as (T_e - T_a)**(1/beta), so quantify the
            # discrepancy in the units the caller actually cares about.
            factor = ((T_e - params["T_a"]) / (T_e_implied - params["T_a"])) ** (
                1 / params["beta"]
            )
            warnings.warn(
                f"T_e = {T_e:.1f} K is inconsistent with G = {G:.3f} and "
                f"N_0 = {params['N_0']}, which together imply T_e = {T_e_implied:.1f} K. "
                f"T_e, G and N_0 all follow from the same engine energy balance, so "
                f"only two of the three are free. Plume timescales will be a factor "
                f"{factor:.2f} of their consistent values. Leave T_e as None to derive it.",
                stacklevel=3,
            )

        return G, T_e, eta_overall

    def _reset_results(self):
        """Resets all result attributes to their initial state."""
        self.total_activated = None
        self.n_2_w = None
        self.AEIi = np.nan
        self.max_supersat = np.nan
        self.n_0_index = np.nan
        self.liquid_growth_results = None
        self.ice_growth_results = None
        self.kappa = None
        self.r_act = None
        self.has_been_run = False

    @property
    def T_actual_subsat_index(self):
        """Finds the index where the simulated plume water vapor crosses below ice saturation."""
        if not self.has_been_run or np.isnan(self.n_0_index):
            return np.nan

        true_pw = self.calculate_true_pw_evolution()
        svp_ice = therm.p_i_0_murphy_koop(self.T)
        with np.errstate(invalid="ignore"):
            difference = true_pw - svp_ice

        # Find the first crossing from positive to negative after formation
        crossings = np.where(np.diff(np.sign(difference)) > 0)[0]
        valid_crossings = crossings[crossings < self.n_0_index]
        return valid_crossings[0] if len(valid_crossings) > 0 else np.nan

    def _run_growth_phases(self, duration_override=None, mix_rh=False):
        """Private helper to run liquid and ice growth calculations post-formation."""
        ii_Tquench = self.n_0_index
        ii_Thom = self.mixing.T_hom_index

        n_0 = self.total_activated[ii_Tquench]
        r_act_quench = self.r_act[ii_Tquench]
        T_quench = self.T[ii_Tquench]
        s_w_initial = self.mixing.s_w[ii_Tquench]

        # --- Vapor Depletion Adjustment ---
        total_liquid_volume = n_0 * (4.0 / 3.0) * np.pi * r_act_quench**3
        rho_water, molar_mass_water = 1000.0, 18.015e-3
        mass_condensed = rho_water * total_liquid_volume
        moles_condensed_per_m3 = mass_condensed / molar_mass_water
        delta_pw = moles_condensed_per_m3 * c.R_GAS * T_quench
        p_sat_w_initial = therm.e_w_murphy_koop(T_quench)
        delta_sw = delta_pw / p_sat_w_initial
        s_w_adjusted = s_w_initial - delta_sw

        # Use the override if provided, otherwise default to 10000s
        duration_total = duration_override if duration_override is not None else 10000.0

        if np.isnan(ii_Thom) or ii_Thom >= ii_Tquench:
            # Direct Ice Growth
            # Start from r_act, as the liquid branch does, and let the ice ODE do
            # the growth. r_act * (1 + kappa) double-counts it, and blows up when
            # formation sits at the end of activation (tau_act -> inf, kappa >> 1).
            t_quench = self.mixing.t()[ii_Tquench]
            r_at_freeze = r_act_quench * c.FREEZE_RADIUS_FACTOR  # mass conserved on freezing
            p_w_at_freeze = (s_w_adjusted + 1) * therm.e_w_murphy_koop(T_quench)
            y0_ice = [
                r_at_freeze,
                (p_w_at_freeze / therm.p_i_0_murphy_koop(T_quench)) - 1,
            ]

            self.ice_growth_results = self.calculate_ice_growth(
                duration_s=duration_total,
                y0=y0_ice,
                t_start=t_quench,
                n_i=n_0,
                mix_rh=mix_rh,
            )
            return

        # Liquid Phase Logic
        t_quench = self.mixing.t()[ii_Tquench]
        t_hom = self.mixing.t()[ii_Thom]
        duration_liquid = t_hom - t_quench

        if duration_liquid > 0:
            # If liquid duration eats up the whole override time (unlikely), handle it
            time_for_liquid = min(duration_liquid, duration_total)
            y0_liquid = [r_act_quench, s_w_adjusted]
            self.liquid_growth_results = self._calculate_liquid_growth(
                duration_s=duration_liquid,
                y0=y0_liquid,
                n_w_const=n_0,
                t_start=t_quench,
                mix_rh=mix_rh,
            )
            # Check if we have time left for ice
            time_remaining = duration_total - time_for_liquid

            if time_remaining > 0:
                # Run Ice Growth
                r_at_hom = (
                    self.liquid_growth_results["radius"][-1] * c.FREEZE_RADIUS_FACTOR
                )  # mass conserved on freezing: ice is less dense than water
                s_w_at_hom = self.liquid_growth_results["supersaturation_water"][-1]
                T_at_hom = self.T[ii_Thom]
                p_w_at_hom = (s_w_at_hom + 1) * therm.e_w_murphy_koop(T_at_hom)
                y0_ice = [
                    r_at_hom,
                    (p_w_at_hom / therm.p_i_0_murphy_koop(T_at_hom)) - 1,
                ]

                # calculate_ice_growth anchors n_i at t_start, so it needs the
                # number density at freezing, not the one back at quenching.
                n_0_hom = (
                    n_0
                    * (self.mixing.D[ii_Thom] / self.mixing.D[ii_Tquench])
                    * (T_quench / T_at_hom)
                )

                self.ice_growth_results = self.calculate_ice_growth(
                    duration_s=time_remaining,
                    y0=y0_ice,
                    t_start=t_hom,
                    n_i=n_0_hom,
                    mix_rh=mix_rh,
                )

    def ri_at_freezing(self):
        """Returns the ice particle radius at the start of the ice growth phase."""
        if not self.ice_growth_results or self.ice_growth_results["radius"].size == 0:
            return np.nan
        return self.ice_growth_results["radius"][0]

    def _terminal_velocity(self, r, T_plume):
        """Calculates particle terminal velocity using Stokes' law."""
        if r <= 0:
            return 0.0
        eta = therm.air_viscosity(T_plume)
        return (2.0 * c.RHO_ICE * c.G_ACCEL * r**2) / (9.0 * eta)

    def calculate_ice_growth(
        self, duration_s, y0, t_start, n_i, num_points=200, mix_rh=False
    ):
        """
        Models the growth of ice particles by solving the coupled ODEs for particle radius
        and supersaturation over ice, including effects from both cooling and dilution.
        """
        # --- Prepare interpolants and initial conditions ---
        unique_t, unique_indices = np.unique(self.mixing.t(), return_index=True)
        interp_T = interp1d(unique_t, self.T[unique_indices], fill_value="extrapolate")
        interp_omega = interp1d(
            unique_t, self.mixing.omega[unique_indices], fill_value="extrapolate"
        )
        interp_D = interp1d(
            unique_t, self.mixing.D[unique_indices], fill_value="extrapolate"
        )

        D_start = interp_D(t_start)
        T_start = interp_T(t_start)

        y0_final = y0

        # Initialize the peak radius tracker. It's still needed to remember the peak.
        r_peak_tracker = [y0[0]]

        r_min = self.r_act[self.n_0_index] if not np.isnan(self.n_0_index) else 1e-9

        fun_args = (n_i, self.enable_sedimentation, interp_D, D_start, T_start)

        # 2. Define the unified ODE function
        def growth_ode(
            t, y, n_i_initial, sedimentation_on, interp_D_func, D_at_start, T_at_start
        ):
            if sedimentation_on:
                raise NotImplementedError(
                    "Sedimentation during ice growth is not included."
                )
            else:
                r_i, s_i = y
                p_ambient_z = (
                    self.mixing.pressure
                )  # Ambient pressure at the plume's altitude

            r_i, s_i = max(r_i, 1e-9), max(s_i, -1.0)

            # Update the dynamic peak radius. This part is still correct.
            r_peak_tracker[0] = max(r_peak_tracker[0], r_i)
            r_peak = r_peak_tracker[0]

            T_plume, omega_t = interp_T(t), interp_omega(t)
            p_i_sat_plume = therm.p_i_0_murphy_koop(T_plume)
            n_i_sat_plume = p_i_sat_plume / (c.K_B * T_plume)
            D_water_t = (
                0.211 * (T_plume / 273.15) ** 1.94 * (101325 / p_ambient_z) * 1e-4
            )
            v_thermal_t = np.sqrt((8 * c.R_GAS * T_plume) / (np.pi * 18.015e-3))

            dr_dt_numerator = c.NU_ICE * v_thermal_t * s_i * n_i_sat_plume
            dr_dt_denominator = 4 * (1 + (v_thermal_t * r_i) / (4 * D_water_t))
            dr_dt_physical = dr_dt_numerator / dr_dt_denominator

            # The final dr/dt value, which we'll use to check for growth vs. shrinkage
            dr_dt = 0.0 if r_i <= r_min and s_i < 0 else dr_dt_physical

            if not self.params.get("variable_number_concentration", False):
                f_active = 1.0
            else:
                raise NotImplementedError(
                    "Variable number concentration during ice growth has been removed"
                )

            # The rest of the calculations proceed using the correctly determined f_active
            # n_i ~ D * rho, and rho ~ 1/T at the plume's fixed ambient pressure.
            D_t = interp_D_func(t)
            n_i_current = n_i_initial * (D_t / D_at_start) * (T_at_start / T_plume)
            n_i_eff = n_i_current * f_active

            L_s = (2.834e6 - 290 * (T_plume - 273.15)) * 18.015e-3 / 6.022e23
            T_dot = self.mixing.cooling_rate_fromtemp(T_plume)
            forcing_cooling = -((s_i + 1) * L_s / (c.K_B * T_plume**2)) * T_dot

            if mix_rh:
                p_i_sat_ambient = therm.p_i_0_murphy_koop(self.params["T_a"])
                forcing_mixing = -omega_t * (
                    (s_i + 1) - self.mixing.p_wa / p_i_sat_ambient
                )
            else:  # mix vapour pressure
                forcing_mixing = -omega_t * (
                    (s_i + 1) - self.mixing.p_wa / p_i_sat_plume
                )

            sink_microphysics = (
                (4 * np.pi * n_i_eff * r_i**2) / (c.NU_ICE * n_i_sat_plume) * dr_dt
            )

            ds_dt = forcing_cooling + forcing_mixing - sink_microphysics

            return [dr_dt, ds_dt]

        # 3. Set up solver events and run
        t_span = [t_start, t_start + duration_s]
        t_eval = np.geomspace(t_span[0], t_span[1], max(num_points, 2000))

        def particle_shrunk_to_core(t, y, *args):
            return y[0] - r_min

        particle_shrunk_to_core.terminal, particle_shrunk_to_core.direction = True, -1

        sol = solve_ivp(
            fun=growth_ode,
            t_span=t_span,
            y0=y0_final,
            t_eval=t_eval,
            args=fun_args,
            method="RK45",
            events=particle_shrunk_to_core,
            rtol=1e-9,
            atol=1e-12,
        )

        # 4. Build and return results, including source/sink terms
        results = {"time": sol.t, "radius": sol.y[0], "supersaturation_ice": sol.y[1]}

        # 5. Recalculate source/sink terms for analysis, using the new logic
        t_sol, y_sol = sol.t, sol.y

        # for debug
        n_i_effs, r_is, dr_dt_nums, dr_dt_dens, f_actives = [], [], [], [], []

        n_cooling, n_mixing, n_micro = [], [], []

        # Initialize a new tracker for the analysis loop to replicate the ODE's statefulness.
        r_peak_analysis = [y0[0]]

        for i in range(len(t_sol)):
            t, y_current = t_sol[i], y_sol[:, i]

            r_i = y_current[0]
            s_i = y_current[1]

            # Update the analysis peak radius for the current time step.
            r_peak_analysis[0] = max(r_peak_analysis[0], r_i)
            r_peak = r_peak_analysis[0]

            # All calculations from here must mirror the ODE function exactly
            p_ambient_z = (
                self.mixing.pressure
            )  # Ambient pressure at the plume's altitude
            r_i, s_i = max(r_i, 1e-9), max(s_i, -1.0)
            T_plume, omega_t = interp_T(t), interp_omega(t)
            p_i_sat_plume = therm.p_i_0_murphy_koop(T_plume)
            n_i_sat_plume = p_i_sat_plume / (c.K_B * T_plume)
            D_water_t = (
                0.211 * (T_plume / 273.15) ** 1.94 * (101325 / p_ambient_z) * 1e-4
            )
            v_thermal_t = np.sqrt((8 * c.R_GAS * T_plume) / (np.pi * 18.015e-3))

            dr_dt_numerator = c.NU_ICE * v_thermal_t * s_i * n_i_sat_plume
            dr_dt_denominator = 4 * (1 + (v_thermal_t * r_i) / (4 * D_water_t))
            dr_dt_physical = dr_dt_numerator / dr_dt_denominator
            dr_dt = 0.0 if r_i <= r_min and s_i < 0 else dr_dt_physical

            if not self.params.get("variable_number_concentration", False):
                f_active = 1.0
            else:
                raise NotImplementedError(
                    "Variable number concentration during ice growth has been removed"
                )

            D_t = interp_D(t)
            n_i_current = n_i * (D_t / D_start) * (T_start / T_plume)
            n_i_eff = n_i_current * f_active

            L_s = (2.834e6 - 290 * (T_plume - 273.15)) * 18.015e-3 / 6.022e23
            T_dot = self.mixing.cooling_rate_fromtemp(T_plume)

            cooling_term = -((s_i + 1) * L_s / (c.K_B * T_plume**2)) * T_dot
            mixing_term = -omega_t * ((s_i + 1) - self.mixing.p_wa / p_i_sat_plume)
            micro_term = (
                (4 * np.pi * n_i_eff * r_i**2) / (c.NU_ICE * n_i_sat_plume) * dr_dt
            )

            n_cooling.append(cooling_term)
            n_mixing.append(mixing_term)
            n_micro.append(-micro_term)  # Append the sink term

        results["forcing_cooling"] = np.array(n_cooling)
        results["forcing_mixing"] = np.array(n_mixing)
        results["sink_microphysics"] = np.array(n_micro)
        results["net_ds_dt"] = np.gradient(
            results["supersaturation_ice"], results["time"]
        )

        return results

    def _calculate_liquid_growth(
        self, duration_s, y0, n_w_const, t_start, num_points=100, mix_rh=False
    ):
        """[PRIVATE] Models the growth of liquid droplets from quenching to freezing using a physically-decoupled ODE."""
        unique_t, unique_indices = np.unique(self.mixing.t(), return_index=True)
        valid_mask = unique_t > 0
        interp_T = interp1d(
            unique_t[valid_mask],
            self.T[unique_indices][valid_mask],
            fill_value="extrapolate",
            bounds_error=False,
        )
        interp_omega = interp1d(
            unique_t[valid_mask],
            self.mixing.omega[unique_indices][valid_mask],
            fill_value="extrapolate",
            bounds_error=False,
        )
        # --- NEW: Add interpolator for D in liquid phase ---
        interp_D = interp1d(
            unique_t[valid_mask],
            self.mixing.D[unique_indices][valid_mask],
            fill_value="extrapolate",
            bounds_error=False,
        )
        D_start = interp_D(t_start)
        T_start = interp_T(t_start)

        def liquid_growth_ode(t, y, n_w_initial, interp_D_func, D_at_start):
            r_w, s_w = max(y[0], 1e-9), max(y[1], -1.0)
            T, omega_t = interp_T(t), interp_omega(t)

            v_thermal_t = np.sqrt((8 * c.R_GAS * T) / (np.pi * 18.015e-3))
            p_ambient_plume = (
                self.mixing.pressure
            )  # Ambient pressure at the plume's altitude
            D_water_t = 0.211 * (T / 273.15) ** 1.94 * (101325 / p_ambient_plume) * 1e-4
            p_sat_w_plume = therm.e_w_murphy_koop(T)
            n_w_sat_t = p_sat_w_plume / (c.K_B * T)

            dr_dt_num = c.NU_WATER * v_thermal_t * s_w * n_w_sat_t
            dr_dt_den = 4 * (1 + (v_thermal_t * r_w) / (4 * D_water_t))
            dr_dt = dr_dt_num / dr_dt_den if dr_dt_den > 0 else 0

            L_v = (2.501e6 - 2370 * (T - 273.15)) * 18.015e-3 / 6.022e23
            T_dot = self.mixing.cooling_rate_fromtemp(T)
            forcing_cooling = -((s_w + 1) * L_v / (c.K_B * T**2)) * T_dot
            if mix_rh:
                p_w_sat_ambient = therm.e_w_murphy_koop(self.mixing.T_a)
                forcing_mixing = -omega_t * (
                    (s_w + 1) - self.mixing.p_wa / p_w_sat_ambient
                )
            else:
                forcing_mixing = -omega_t * (
                    (s_w + 1) - self.mixing.p_wa / p_sat_w_plume
                )

            # n_w is a number density, so it follows D * rho, and rho ~ 1/T at
            # the plume's fixed ambient pressure. The droplets have to dilute in
            # step with the vapour the mixing term is diluting, or total water
            # (vapour + condensate) drifts off the mixing line.
            D_t = interp_D_func(t)
            n_w_current = n_w_initial * (D_t / D_at_start) * (T_start / T)

            sink_microphysics = (
                (4 * np.pi * n_w_current * r_w**2) / (c.NU_WATER * n_w_sat_t) * dr_dt
            )
            ds_dt = forcing_cooling + forcing_mixing - sink_microphysics

            return [dr_dt, ds_dt]

        t_span = [t_start, t_start + duration_s]
        t_eval = np.linspace(t_span[0], t_span[1], num_points)
        # --- NEW: Pass arguments to liquid growth ODE ---
        fun_args_liquid = (n_w_const, interp_D, D_start)

        sol = solve_ivp(
            fun=liquid_growth_ode,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method="RK45",
            args=fun_args_liquid,
            rtol=1e-9,
            atol=1e-12,
        )

        results = {"time": sol.t, "radius": sol.y[0], "supersaturation_water": sol.y[1]}

        # Recalculate source/sink terms for analysis
        t_sol, y_sol = sol.t, sol.y
        n_cooling, n_mixing, n_micro = [], [], []

        for i in range(len(t_sol)):
            t, y_current = t_sol[i], y_sol[:, i]
            r_w, s_w = max(y_current[0], 1e-9), max(y_current[1], -1.0)

            T, omega_t = interp_T(t), interp_omega(t)
            v_thermal_t = np.sqrt((8 * c.R_GAS * T) / (np.pi * 18.015e-3))
            p_ambient_plume = (
                self.mixing.pressure
            )  # Ambient pressure at the plume's altitude
            D_water_t = 0.211 * (T / 273.15) ** 1.94 * (101325 / p_ambient_plume) * 1e-4
            p_sat_w_plume = therm.e_w_murphy_koop(T)
            n_w_sat_t = p_sat_w_plume / (c.K_B * T)

            dr_dt_num = c.NU_WATER * v_thermal_t * s_w * n_w_sat_t
            dr_dt_den = 4 * (1 + (v_thermal_t * r_w) / (4 * D_water_t))
            dr_dt = dr_dt_num / dr_dt_den if dr_dt_den > 0 else 0

            L_v = (2.501e6 - 2370 * (T - 273.15)) * 18.015e-3 / 6.022e23
            T_dot = self.mixing.cooling_rate_fromtemp(T)

            forcing_cooling = -((s_w + 1) * L_v / (c.K_B * T**2)) * T_dot
            forcing_mixing = -omega_t * ((s_w + 1) - self.mixing.p_wa / p_sat_w_plume)

            # Note: mirrors the diluted number density used in the ODE
            n_w_current = n_w_const * (interp_D(t) / D_start) * (T_start / T)
            sink_microphysics = (
                (4 * np.pi * n_w_current * r_w**2) / (c.NU_WATER * n_w_sat_t) * dr_dt
            )

            n_cooling.append(forcing_cooling)
            n_mixing.append(forcing_mixing)
            n_micro.append(-sink_microphysics)

        results["forcing_cooling"] = np.array(n_cooling)
        results["forcing_mixing"] = np.array(n_mixing)
        results["sink_microphysics"] = np.array(n_micro)
        results["net_ds_dt"] = np.gradient(
            results["supersaturation_water"], results["time"]
        )

        return results

    def calculate_true_pw_evolution(self):
        """Calculates the physical water vapor pressure evolution post-condensation."""
        if not self.has_been_run or np.isnan(self.n_0_index):
            return self.mixing._p_mw_vals.copy()

        final_pw = np.full_like(self.T, np.nan)
        ii_Tquench = self.n_0_index
        mask_pre_quench = self.T >= self.T[ii_Tquench]
        final_pw[mask_pre_quench] = self.mixing._p_mw_vals[mask_pre_quench]

        unique_t, idx = np.unique(self.mixing.t(), return_index=True)
        interp_T_from_t = interp1d(
            unique_t[unique_t > 0],
            self.T[idx][unique_t > 0],
            bounds_error=False,
            fill_value="extrapolate",
        )

        if self.liquid_growth_results:
            res = self.liquid_growth_results
            solved_T = interp_T_from_t(res["time"])
            pw = (res["supersaturation_water"] + 1) * therm.e_w_murphy_koop(solved_T)
            interp_pw = interp1d(solved_T, pw, bounds_error=False, fill_value=np.nan)
            ii_Thom = self.mixing.T_hom_index
            mask = (self.T < self.T[ii_Tquench]) & (self.T >= self.T[ii_Thom])
            final_pw[mask] = interp_pw(self.T[mask])

        if self.ice_growth_results:
            res = self.ice_growth_results
            solved_T = interp_T_from_t(res["time"])
            pw = (res["supersaturation_ice"] + 1) * therm.p_i_0_murphy_koop(solved_T)
            interp_pw = interp1d(solved_T, pw, bounds_error=False, fill_value=np.nan)
            ii_Thom = self.mixing.T_hom_index
            mask = self.T < self.T[ii_Thom]
            final_pw[mask] = interp_pw(self.T[mask])

        if np.any(np.isnan(final_pw)):
            # Fill any remaining NaNs (due to extrapolation) with mixing line between final known pw and ambient
            last_valid_index = np.where(~np.isnan(final_pw))[0][0]
            p_w_final = final_pw[last_valid_index]
            T_final = self.T[last_valid_index]
            p_w_ambient = (
                therm.p_i_0_murphy_koop(self.params["T_a"]) * self.mixing.RHi_a
            )
            T_ambient = self.params["T_a"]
            mask = np.isnan(final_pw) & (self.T < T_final)
            final_pw[mask] = p_w_final + (p_w_ambient - p_w_final) * (
                (self.T[mask] - T_final) / (T_ambient - T_final)
            )

        return final_pw

    def calculate_optical_depth(self):
        """Calculates the contrail optical depth (OD) over time."""
        if not self.has_been_run or (
            self.liquid_growth_results is None and self.ice_growth_results is None
        ):
            return None

        # Label each point by the phase it came from: the liquid and ice
        # results share the freezing time, so a test on time alone would give
        # the last droplet the optics of ice.
        times, radii, liquid = [], [], []
        if self.liquid_growth_results:
            times.extend(self.liquid_growth_results["time"])
            radii.extend(self.liquid_growth_results["radius"])
            liquid.extend([True] * len(self.liquid_growth_results["time"]))
        if self.ice_growth_results:
            times.extend(self.ice_growth_results["time"])
            radii.extend(self.ice_growth_results["radius"])
            liquid.extend([False] * len(self.ice_growth_results["time"]))

        if not times:
            return None

        sort_indices = np.argsort(times, kind="stable")
        time, radius = np.array(times)[sort_indices], np.array(radii)[sort_indices]
        is_liquid = np.array(liquid)[sort_indices]

        unique_t, idx = np.unique(self.mixing.t(), return_index=True)
        interp_D = interp1d(unique_t, self.mixing.D[idx], fill_value="extrapolate")
        interp_rho = interp1d(
            unique_t, self.mixing.air_density[idx], fill_value="extrapolate"
        )
        D_t, rho_t = interp_D(time), interp_rho(time)

        # D is a mass mixing ratio, so the plume air mass per unit length is
        # M_e / D and the cross-section is A = M_e / (D * rho). The plume is
        # still warmer than ambient while it dilutes, so rho is not constant.
        # Taking d0 as the plume diameter at the exhaust plane (D = 1, T = T_e)
        # gives d = d0 * sqrt(rho_e / (D * rho)).
        d_t = self.d0 * np.sqrt(self.mixing.rho_e / (D_t * rho_t))

        # Ice number per unit plume length is conserved, so n_i = N_L / A ~ D * rho.
        D_at_formation = self.mixing.D[self.n_0_index]
        rho_at_formation = self.mixing.air_density[self.n_0_index]
        n_i_at_formation = self.total_activated[self.n_0_index]
        n_i_t = n_i_at_formation * (D_t * rho_t) / (D_at_formation * rho_at_formation)

        # Refractive indices at 550 nm. Ice: n = 1.31, k ~ 3e-9 (Warren and
        # Brandt, 2008), i.e. effectively non-absorbing. This was 1.36 + 0.06j,
        # which made the crystals strongly absorbing and inflated tau by ~20%
        # (far more for the smallest, sublimating crystals).
        m_water, m_ice = 1.333, 1.31 + 0j

        qext = np.zeros_like(radius, dtype=float)
        if np.any(is_liquid):
            qext[is_liquid], _, _, _ = mie.efficiencies_mx(
                m_water, 2 * np.pi * radius[is_liquid] / 0.550e-6
            )
        if np.any(~is_liquid):
            qext[~is_liquid], _, _, _ = mie.efficiencies_mx(
                m_ice, 2 * np.pi * radius[~is_liquid] / 0.550e-6
            )

        optical_depth = np.pi * radius**2 * qext * n_i_t * d_t
        return {"time": time, "optical_depth": optical_depth}

    def run_vortex_phase(self):
        """
        Extends the simulation by integrating two separate parcels:
        1. Secondary Wake: Continues exact Jet Phase physics.
        2. Primary Wake: Sinks adiabatically with NO mixing forcing.
        """
        # --- A. Initial Conditions ---
        prev_res = self.ice_growth_results
        t_start = prev_res["time"][-1]
        r_0 = prev_res["radius"][-1]
        s_0 = prev_res["supersaturation_ice"][-1]

        # Backfill history (Same as before)
        new_keys_to_init = [
            "radius_primary",
            "radius_secondary",
            "supersaturation_primary",
            "supersaturation_secondary",
            "forcing_cooling_primary",
            "forcing_cooling_secondary",
            "forcing_mixing_primary",
            "forcing_mixing_secondary",
            "sink_microphysics_primary",
            "sink_microphysics_secondary",
            "T_dot_primary",
            "T_dot_secondary",
        ]
        for k in new_keys_to_init:
            if k not in prev_res:
                base_key = k.replace("_primary", "").replace("_secondary", "")
                if base_key in prev_res:
                    prev_res[k] = prev_res[base_key]
                else:
                    prev_res[k] = np.zeros_like(prev_res["time"])

        D_at_form = self.mixing.D[self.n_0_index]
        n_activated = self.total_activated[self.n_0_index]

        # Prepare Interpolators
        unique_t, unique_indices = np.unique(self.mixing.t(), return_index=True)
        valid = unique_t > 0
        t_mix_arr = unique_t[valid]

        interp_T = interp1d(
            t_mix_arr, self.T[unique_indices][valid], fill_value="extrapolate"
        )
        interp_omega = interp1d(
            t_mix_arr,
            self.mixing.omega[unique_indices][valid],
            fill_value="extrapolate",
        )
        interp_D = interp1d(
            t_mix_arr, self.mixing.D[unique_indices][valid], fill_value="extrapolate"
        )

        D_start = interp_D(t_start)
        n_0_total_local = n_activated * (D_start / D_at_form)

        # Environment & Mass Density Correction
        T_amb = self.params["T_a"]
        P_amb = self.mixing.pressure
        M_AIR = 28.96e-3
        rho_air = (P_amb * M_AIR) / (c.R_GAS * T_amb)

        # Vortex Dynamics
        b = self.ac_props["span"]
        V = self.ac_props["speed"]
        M = self.ac_props["mass"]
        Gamma_0 = (4 * M * 9.81) / (np.pi * rho_air * V * b)
        w_0 = Gamma_0 / (2 * np.pi * (np.pi * b / 4.0))
        tau = self.ac_props["tau_vortex"]

        # Partitioning
        eta = self.params.get("eta", 1.0)

        # --- B. Solve Coupled ODEs ---
        y0 = [0.0, r_0, s_0, r_0, s_0]
        t_span = [0, 180]

        sol = solve_ivp(
            fun=self._vortex_ode,
            t_span=t_span,
            y0=y0,
            # Pass 'eta' to the ODE to scale the populations
            args=(
                w_0,
                tau,
                T_amb,
                P_amb,
                n_0_total_local,
                eta,
                interp_T,
                interp_omega,
                interp_D,
                t_start,
                D_start,
            ),
            method="RK45",
            max_step=1.0,
        )

        # --- C. Process Results ---
        time_vortex = sol.t + t_start
        z_depth = sol.y[0]
        r_prim = np.maximum(sol.y[1], 0)
        s_prim = sol.y[2]
        r_sec = np.maximum(sol.y[3], 0)
        s_sec = sol.y[4]

        # Calculate Forcings
        f_cool_p, f_mix_p, f_sink_p, t_dot_p_arr = [], [], [], []
        f_cool_s, f_mix_s, f_sink_s, t_dot_s_arr = [], [], [], []

        for i, t_curr in enumerate(time_vortex):
            # 1. PRIMARY WAKE
            w_curr = w_0 * np.exp(-sol.t[i] / tau)
            T_p = T_amb + c.GAMMA_DRY * z_depth[i]
            T_dot_p_val = c.GAMMA_DRY * w_curr

            rho_p = (
                (P_amb + (P_amb * M_AIR / (c.R_GAS * T_p)) * 9.81 * z_depth[i])
                * M_AIR
                / (c.R_GAS * T_p)
            )
            rho_amb = (P_amb * M_AIR) / (c.R_GAS * T_amb)

            # SCALING FIX: Scale D_eff by (1-eta) to represent partition fraction
            D_p_eff = D_start * (rho_p / rho_amb)
            n_prim_eff = n_0_total_local * (1 - eta) * (rho_p / rho_amb)

            # We pass the pre-scaled 'n_prim_eff' by setting D_t=1 and D_0=1 in helper,
            # OR pass n_0_total and the scaled D. Let's pass scaled D.
            # D_p_passed = D_p_eff * (1 - eta)

            fc_p, fm_p, fs_p = self._calculate_forcings(
                r_prim[i],
                s_prim[i],
                T_p,
                n_0_total_local * (1 - eta),
                D_p_eff,
                D_start,
                omega=0.0,
                include_mixing=False,
                T_dot_override=T_dot_p_val,
            )
            f_cool_p.append(fc_p)
            f_mix_p.append(fm_p)
            f_sink_p.append(fs_p)
            t_dot_p_arr.append(T_dot_p_val)

            # 2. SECONDARY WAKE
            T_s = interp_T(t_curr)
            omega_s = interp_omega(t_curr)
            D_s = interp_D(t_curr)
            T_dot_s_val = -omega_s * (T_s - T_amb)

            # SCALING FIX: Use n_0 * eta
            fc_s, fm_s, fs_s = self._calculate_forcings(
                r_sec[i],
                s_sec[i],
                T_s,
                n_0_total_local * eta,
                D_s,
                D_start,
                omega=omega_s,
                include_mixing=True,
                T_dot_override=T_dot_s_val,
                T_start=interp_T(t_start),
            )
            f_cool_s.append(fc_s)
            f_mix_s.append(fm_s)
            f_sink_s.append(fs_s)
            t_dot_s_arr.append(T_dot_s_val)

        # Combination
        with np.errstate(invalid="ignore"):
            r2_weighted = (1 - eta) * r_prim**2 + eta * r_sec**2
            r_combined = np.sqrt(r2_weighted)
            r_combined = np.nan_to_num(r_combined)

        keys_to_extend = {
            "time": time_vortex,
            "radius": r_combined,
            "supersaturation_ice": s_sec,
            "radius_primary": r_prim,
            "radius_secondary": r_sec,
            "supersaturation_primary": s_prim,
            "supersaturation_secondary": s_sec,
            "forcing_cooling_primary": np.array(f_cool_p),
            "forcing_mixing_primary": np.array(f_mix_p),
            "sink_microphysics_primary": np.array(f_sink_p),
            "forcing_cooling_secondary": np.array(f_cool_s),
            "forcing_mixing_secondary": np.array(f_mix_s),
            "sink_microphysics_secondary": np.array(f_sink_s),
            "T_dot_primary": np.array(t_dot_p_arr),
            "T_dot_secondary": np.array(t_dot_s_arr),
            "forcing_cooling": np.array(f_cool_s),
            "forcing_mixing": np.array(f_mix_s),
            "sink_microphysics": np.array(f_sink_s),
            "net_ds_dt": np.gradient(s_sec, time_vortex),
        }

        for key, new_vals in keys_to_extend.items():
            if key in prev_res:
                prev_res[key] = np.concatenate([prev_res[key], new_vals[1:]])
            else:
                prev_res[key] = new_vals[1:]

    def _vortex_ode(
        self,
        t,
        y,
        w_0,
        tau,
        T_amb,
        P_amb,
        n_i_total_start,
        eta,
        interp_T,
        interp_omega,
        interp_D,
        t_offset,
        D_start,
    ):
        z, r_p, s_p, r_s, s_s = y
        sim_time = t + t_offset
        w = w_0 * np.exp(-t / tau)
        dz_dt = w

        # --- 1. SECONDARY WAKE (Mixing) ---
        T_s = interp_T(sim_time)
        omega_s = interp_omega(sim_time)
        D_s = interp_D(sim_time)

        # SCALING FIX: Apply 'eta' to reduce competition
        dr_s, ds_s = self._calculate_derivatives_helper(
            r_s,
            s_s,
            T_s,
            P_amb,
            omega_s,
            n_i_total_start * eta,
            D_s,
            D_start,  # <--- n * eta
            include_mixing=True,
            T_start=interp_T(t_offset),
        )

        # --- 2. PRIMARY WAKE (Sinking) ---
        T_p = T_amb + c.GAMMA_DRY * z
        M_AIR = 28.96e-3
        rho_est = (P_amb * M_AIR) / (c.R_GAS * T_p)
        P_p = P_amb + rho_est * 9.81 * z

        T_dot_p = c.GAMMA_DRY * w
        rho_amb = (P_amb * M_AIR) / (c.R_GAS * T_amb)
        rho_p = (P_p * M_AIR) / (c.R_GAS * T_p)
        D_p_eff = D_start * (rho_p / rho_amb)

        # SCALING FIX: Apply '(1-eta)' to reduce competition
        dr_p, ds_p = self._calculate_derivatives_helper(
            r_p,
            s_p,
            T_p,
            P_p,
            0.0,
            n_i_total_start * (1 - eta),
            D_p_eff,
            D_start,  # <--- n * (1-eta)
            include_mixing=False,
            T_dot_override=T_dot_p,
        )

        return [dz_dt, dr_p, ds_p, dr_s, ds_s]

    def _calculate_forcings(
        self,
        r,
        s,
        T,
        n_0,
        D_t,
        D_0,
        omega,
        include_mixing,
        T_dot_override=None,
        T_start=None,
    ):
        """Helper to calculate individual ds/dt terms for diagnostics."""
        r = max(r, 1e-9)

        # 1. Cooling Term
        L_s = (2.834e6 - 290 * (T - 273.15)) * 18.015e-3 / 6.022e23
        if T_dot_override is not None:
            T_dot = T_dot_override
        else:
            T_dot = self.mixing.cooling_rate_fromtemp(T)
        term_cooling = -((s + 1) * L_s / (c.K_B * T**2)) * T_dot

        # 2. Mixing Term
        if include_mixing:
            p_sat = therm.p_i_0_murphy_koop(T)
            term_mixing = -omega * ((s + 1) - self.mixing.p_wa / p_sat)
        else:
            term_mixing = 0.0

        # 3. Sink Term
        # Need dr/dt first
        P_local = self.mixing.pressure  # approx
        D_water = 0.211 * (T / 273.15) ** 1.94 * (101325 / P_local) * 1e-4
        v_th = np.sqrt((8 * c.R_GAS * T) / (np.pi * 18.015e-3))
        p_sat_ice = therm.p_i_0_murphy_koop(T)
        n_i_sat = p_sat_ice / (c.K_B * T)

        num = c.NU_ICE * v_th * s * n_i_sat
        den = 4 * (1 + (v_th * r) / (4 * D_water))
        dr_dt = num / den if (r > 1e-9 or s > 0) else 0.0

        n_eff = n_0 * (D_t / D_0)
        if T_start is not None:
            n_eff *= T_start / T
        term_sink = (4 * np.pi * n_eff * r**2) / (c.NU_ICE * n_i_sat) * dr_dt

        return (
            term_cooling,
            term_mixing,
            -term_sink,
        )  # Return sink as negative value for plot

    def _calculate_derivatives_helper(
        self,
        r_i,
        s_i,
        T_plume,
        P_local,
        omega_t,
        n_i_start,
        D_t,
        D_start,
        include_mixing=True,
        T_dot_override=None,
        T_start=None,
    ):
        """
        Helper that replicates the microphysics equations from growth_ode.

        n_i scales as D * rho. Pass T_start for a mixing parcel, whose density
        follows its temperature at fixed pressure; the sinking primary wake
        instead carries its density change in D_t and leaves T_start as None.
        """
        r_i = max(r_i, 1e-9)
        s_i = max(s_i, -1.0)

        # Constants
        p_sat_ice = therm.p_i_0_murphy_koop(T_plume)
        n_i_sat = p_sat_ice / (c.K_B * T_plume)
        D_water = 0.211 * (T_plume / 273.15) ** 1.94 * (101325 / P_local) * 1e-4
        v_th = np.sqrt((8 * c.R_GAS * T_plume) / (np.pi * 18.015e-3))

        # Growth Rate (dr/dt)
        num = c.NU_ICE * v_th * s_i * n_i_sat
        den = 4 * (1 + (v_th * r_i) / (4 * D_water))
        dr_dt = num / den if (r_i > 1e-9 or s_i > 0) else 0.0

        # Supersaturation Change (ds/dt)
        L_s = (2.834e6 - 290 * (T_plume - 273.15)) * 18.015e-3 / 6.022e23

        if T_dot_override is not None:
            T_dot = T_dot_override
        else:
            T_dot = self.mixing.cooling_rate_fromtemp(T_plume)

        term_cooling = -((s_i + 1) * L_s / (c.K_B * T_plume**2)) * T_dot

        if include_mixing:
            term_mixing = -omega_t * ((s_i + 1) - self.mixing.p_wa / p_sat_ice)
        else:
            term_mixing = 0.0

        n_i_eff = n_i_start * (D_t / D_start)
        if T_start is not None:
            n_i_eff *= T_start / T_plume
        term_micro = (4 * np.pi * n_i_eff * r_i**2) / (c.NU_ICE * n_i_sat) * dr_dt

        ds_dt = term_cooling + term_mixing - term_micro

        return dr_dt, ds_dt
