# contrail_model/results.py

"""
Defines the SimulationResults class to store and access simulation output.
"""

import numpy as np
from scipy.interpolate import interp1d

# from transitrails.model.core.simulation import ContrailSimulation

class SimulationResults:
    """
    A container for the results of a contrail simulation.
    
    This object holds references to the simulation parameters and all
    calculated output data, providing a clean interface for analysis
    and plotting.
    """
    def __init__(self, simulation_instance:"ContrailSimulation"):
        """
        Initializes the results object.

        Args:
            simulation_instance: The ContrailSimulation instance after a run.
        """
        self.params = simulation_instance.params
        self.mixing = simulation_instance.mixing
        self.particle_modes = simulation_instance.particle_modes
        
        # --- Key Simulation Outputs ---
        self.AEIi = simulation_instance.AEIi
        self.max_supersat = simulation_instance.max_supersat
        self.n_0_index = simulation_instance.n_0_index
        self.T_actual_subsat_index = simulation_instance.T_actual_subsat_index

        # --- Time-resolved Data ---
        self.time = simulation_instance.mixing.t()
        self.liquid_growth_results = simulation_instance.liquid_growth_results
        self.ice_growth_results = simulation_instance.ice_growth_results
        self.optical_depth_results = None # To be calculated on demand
        
        # --- Diagnostic Data ---
        self.T = simulation_instance.T
        self.total_activated = simulation_instance.total_activated
        self.n_2_w = simulation_instance.n_2_w
        self.true_pw_evolution = simulation_instance.calculate_true_pw_evolution()
        self.kappa_diagnostic = simulation_instance.kappa
        self.r_act_diagnostic = simulation_instance.r_act
        

        # --- Flag for Convenience ---
        self.contrail_formed = not np.isnan(self.AEIi)

        # --- 🐛 FIXED: Calculate and store derived properties ---
        if self.contrail_formed:
            # Properties at the point of freezing/formation
            self.ri_frz = simulation_instance.ri_at_freezing()
            self.t_frz = self.mixing.t()[self.n_0_index]
            self.T_act = self.T[self.n_0_index]
            
            # Properties at the point of sub-saturation
            if not np.isnan(self.T_actual_subsat_index):
                self.t_subs = self.mixing.t()[self.T_actual_subsat_index]
                self.T_subs = self.T[self.T_actual_subsat_index]
                
                self.t_mixing_line_subsat = self.mixing.t_mixing_line_subsat
                
                # Interpolate to find the radius at the exact time of sub-saturation
                if self.ice_growth_results and self.ice_growth_results['radius'].size > 0:
                    interp_radius = interp1d(
                        self.ice_growth_results['time'], 
                        self.ice_growth_results['radius'], 
                        bounds_error=False, 
                        fill_value=np.nan
                    )
                    self.ri_subs = float(interp_radius(self.t_subs))
                else:
                    self.ri_subs = np.nan
            else:
                self.t_subs = np.nan
                self.T_subs = np.nan
                self.ri_subs = np.nan
                self.t_mixing_line_subsat = np.nan
        else:
            # If no contrail formed, ensure all properties exist as NaN
            self.ri_frz = np.nan
            self.t_frz = np.nan
            self.T_act = np.nan
            self.t_subs = np.nan
            self.ri_subs = np.nan
            
    @property
    def t_obs(self):
        """
        Calculates the observable lifetime based on optical depth results, threshold tau=0.1.
        Returns NaN if no contrail formed or no optical depth data is available.
        """
        if not self.contrail_formed or self.optical_depth_results is None:
            return np.nan
        
        t_obs, _ = observable_lifetime(self.optical_depth_results, threshold=0.1)
        return t_obs
    
    @property
    def tau_max(self):
        """
        Returns the maximum optical depth reached during the simulation.
        Returns NaN if no contrail formed or no optical depth data is available.
        """
        if not self.contrail_formed or self.optical_depth_results is None:
            return np.nan
        
        return np.nanmax(self.optical_depth_results["optical_depth"])

    def __repr__(self):
        if not self.contrail_formed:
            return "SimulationResults(Contrail did not form)"
        if self.optical_depth_results is not None:
            t_obs, _ = observable_lifetime(self.optical_depth_results, threshold=0.1)
            peak_tau = np.nanmax(self.optical_depth_results["optical_depth"])
        else:
            t_obs = np.nan
            peak_tau = np.nan
        
        return (
            f"SimulationResults(\n"
            f"  AEIi: {self.AEIi:.2e} #/kg\n"
            f"  Max Supersaturation: {self.max_supersat:.3f}\n"
            f"  Formation Temperature (T0): {self.T[self.n_0_index]:.2f} K\n"
            f"  Radius at Freeze: {self.ri_frz * 1e6:.3f} um\n"
            f"  Persistence Time (until plume subsaturation): {self.t_subs:.2f} s\n" +
            (f"  Observable Lifetime (tau_threshold = 0.1): {t_obs:.2f} s\n" if not np.isnan(t_obs) else "") +
            (f"  Peak Optical Depth: {peak_tau:.2f}\n" if not np.isnan(peak_tau) else "") +
            f")"
        )
        
        
def observable_lifetime(od_results, threshold=1.0):
        """
        Calculates observable lifetime based on pre-calculated optical depth results.
        """
        if (
            od_results is None
            or len(od_results["time"]) == 0
            or od_results["optical_depth"].max() < threshold
        ):
            return 0, (np.nan, np.nan)

        visible_mask = od_results["optical_depth"] > threshold
        visible_indices = np.where(visible_mask)[0]
        # Contrail forms but never exceeds the detection threshold
        if visible_indices.size == 0:
            return 0.0, (np.nan, np.nan)


        t_start = od_results["time"][visible_indices[0]]
        end_idx = visible_indices[-1]
        t_end = od_results["time"][end_idx]
        t_obs = t_end - t_start

        return t_obs, (t_start, t_end)