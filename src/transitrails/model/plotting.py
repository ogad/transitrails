# contrail_model/plotting.py

"""
This module provides functions to plot the results of a contrail simulation.
Each function takes a SimulationResults object as input.
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from .core import thermodynamics as therm
from matplotlib.lines import Line2D

def plot_thermodynamics(results, ax=None, **plot_kwargs):
    """Plots the thermodynamic mixing diagram with full annotations."""
    if ax is None:
        fig, ax = plt.subplots()

    temps = results.T
    temps_linspace = np.linspace(200,250, 500)
    mixing_line = results.mixing._p_mw_vals
    svp_i = therm.p_i_0_murphy_koop(temps_linspace)
    svp_l = therm.e_w_murphy_koop(temps_linspace)
    plume_p_w = results.true_pw_evolution

    style = {'lw': 2, 'linestyle': '--', 'color':'pink', 'label': "Plume Vapour Pressure"}
    style.update(plot_kwargs)


    # Annotate key points
    points = {
        'T_x': (results.mixing.T_x_index, mixing_line, 'x', '$T_x$'),
        # 'T_n': (results.mixing.T_n_index, mixing_line, 'P', '$T_n$'),
        'T_0': (results.n_0_index, mixing_line, 'X', '$T_0$'),
        'T_hom': (results.mixing.T_hom_index, plume_p_w, '*', '$T_{hom}$'),
        'T_sub,plume': (results.T_actual_subsat_index, plume_p_w, 'o', '$T_{sub,plume}$')
    }
    for label, (idx, y_data, marker, txt) in points.items():
        if not np.isnan(idx):
            ax.plot(temps[idx], y_data[idx], marker=marker, color='k', ls='', 
                    label=f"{txt}={temps[idx]:.1f} K")

    ax.plot(results.mixing.T_a, results.mixing.p_wa, 'k+', markersize=10, label=f'$T_a$={results.params["T_a"]:.1f} K')
    
    ax.plot(temps_linspace, svp_i, 'k--', label='SVP Ice')
    ax.plot(temps_linspace, svp_l, 'k:', label="SVP Liquid")
    ax.plot(temps, mixing_line, 'r-', label='Mixing Line')
    ax.plot(temps, plume_p_w, **style)
    
    ax.set(ylabel="$p_w$ (Pa)", xlabel="$T_{plume}$ (K)", xlim=(temps.min(), temps.max()), ylim=(0, None))
    ax.legend(fontsize='small')
    ax.set_title(f"Thermodynamics: $T_a={results.params['T_a']}$ K, $RHi_a={results.params['RHi_a']:.2f}$")
    
    ax.set_ylim(0, 100)
    ax.set_xlim(200,250)
    return ax

def plot_intersection(results, ax=None):
    """Plots the n_w1 vs n_w2 intersection diagram."""
    if ax is None:
        fig, ax = plt.subplots()

    ax.plot(results.T, results.total_activated, label='$n_{w,1}$ (activated)')
    ax.plot(results.T, results.n_2_w, label='$n_{w,2}$ (required for quench)')

    if not np.isnan(results.n_0_index):
        idx = results.n_0_index
        ax.axvline(results.T[idx], color='k', linestyle='--', label=f'Intersection T={results.T[idx]:.1f} K')
        ax.plot(results.T[idx], results.total_activated[idx], 'ro')

    ax.set_yscale('log')
    ax.set(xlabel="$T_{plume}$ (K)", ylabel="Droplet Number Conc. ($m^{-3}$)")
    ax.set_title(f"Intersection: $T_a={results.params['T_a']}$ K, $RHi_a={results.params['RHi_a']:.2f}$")
    ax.legend(fontsize='small')
    ax.grid(True,  alpha=0.6)
    ax.set_xlim(results.T.min(), results.T.max())
    ax.set_ylim(1e10, 1e14)
    return ax

def plot_growth_evolution(results, ax=None, x='time', **plot_kwargs):
    """Plots the evolution of the particle radius over time."""
    if results.ice_growth_results is None and results.liquid_growth_results is None:
        print("No contrail formed or growth could not be calculated.")
        return
        
    if ax is None:
        fig, ax = plt.subplots()

    
    if results.liquid_growth_results:
        res = results.liquid_growth_results
        if x in res:
            ax.plot(res[x], res['radius'] * 1e6, label="Liquid droplet growth", **plot_kwargs)
        elif x == 'temperature':
            temp_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
            ax.plot(temp_vals, res['radius'] * 1e6, label="Liquid droplet growth", **plot_kwargs)

    if results.ice_growth_results:
        res = results.ice_growth_results
        color = plot_kwargs.pop('color') # Continue line color
        if 'radius_primary' in res and 'radius_secondary' in res:
            if x in res:
                ax.plot(res[x], res['radius_primary'] * 1e6, linestyle='--', color='gray', label='Primary Plume Radius')
                ax.plot(res[x], res['radius_secondary'] * 1e6, linestyle=':', color='gray', label='Secondary Plume Radius')
            elif x == 'temperature':
                temp_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
                ax.plot(temp_vals, res['radius_primary'] * 1e6, linestyle='--', color='gray', label='Primary Plume Radius')
                ax.plot(temp_vals, res['radius_secondary'] * 1e6, linestyle=':', color='gray', label='Secondary Plume Radius')
                
        if x in res:
            ax.plot(res[x], res['radius'] * 1e6, color=color, label="Ice crystal growth", **plot_kwargs)
        elif x == 'temperature':
            temp_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
            ax.plot(temp_vals, res['radius'] * 1e6, color=color, label="Ice crystal growth", **plot_kwargs)
        

    # # Annotate key times
    # if not np.isnan(results.n_0_index):
    #     t_quench = results.mixing.t()[results.n_0_index]
    #     if x == 'temperature':
    #         t_quench = results.T[results.n_0_index]
    #     ax.axvline(t_quench, color='k', linestyle='--', alpha=0.7, label='$t_0$ (Quench)')
    # if not np.isnan(results.mixing.T_hom_index):
    #     t_hom = results.mixing.t()[results.mixing.T_hom_index]
    #     if x == 'temperature':
    #         t_hom = results.T[results.mixing.T_hom_index]
    #     ax.axvline(t_hom, color='c', linestyle=':', alpha=0.8, label='$t_*$ (Freeze)')
    # if not np.isnan(results.T_actual_subsat_index):
    #     t_sub = results.mixing.t()[results.T_actual_subsat_index]
    #     if x == 'temperature':
    #         t_sub = results.T[results.T_actual_subsat_index]
    #     ax.axvline(t_sub, color='r', linestyle='-.', alpha=0.7, label='$t_{sub}$ (Subsaturation)')

    if x == 'time':
        ax.set_xscale('log')
        ax.set_xlabel("Time Since Exhaust (s)")
    ax.set_ylabel("Particle Radius (\\unit{\\micro\\meter})")
    ax.set_title("Evolution of Particle Radius")
    ax.legend(fontsize='small')
    ax.grid(True,  alpha=0.6)
    return ax

def plot_optical_depth(results, ax=None, threshold=0.01, x='time'):
    """Plots the evolution of the contrail optical depth over time."""
    if results.optical_depth_results is None:
        print("Optical depth not calculated. Run simulation.calculate_optical_depth() first.")
        return

    if ax is None:
        fig, ax = plt.subplots()
        
    od_res = results.optical_depth_results
    if x in od_res:
        x_vals = od_res[x]
    elif x == 'temperature':
        # interpolate temperature over time
        x_vals = np.interp(od_res['time'], results.mixing.t()[::-1], results.T[::-1])
    else:
        raise ValueError(f"Unknown x-axis variable '{x}' for optical depth plot.")
        
    ax.plot(x_vals, od_res['optical_depth'], label='Optical Depth')

    ax.axhline(threshold, color='k', linestyle='--', alpha=0.7, label=f'Visibility Threshold ({threshold})')

    if (od_res['optical_depth'] > threshold).any():
        t_start = od_res['time'][od_res['optical_depth'] > threshold][0]
        t_end = od_res['time'][od_res['optical_depth'] > threshold][-1]
        if x == 'time':
            x_start = t_start
            x_end = t_end
        elif x == 'temperature':
            x_start = np.interp(t_start, results.mixing.t()[::-1], results.T[::-1])
            x_end = np.interp(t_end, results.mixing.t()[::-1], results.T[::-1])
        ax.axvspan(x_start, x_end, color='green', alpha=0.2, label=f"Observable: {t_end - t_start:.1f} s")
        
    if x == 'time':
        ax.set_xscale('log')
        ax.set_xlabel("Time Since Exhaust (s)")
    ax.set_ylabel("Contrail Optical Depth")
    ax.set_title("Evolution of Contrail Optical Depth")
    ax.legend(fontsize='small')
    ax.grid(True,  alpha=0.6)
    ax.set_ylim(0, None)
    return ax




# def plot_growth_sources_sinks(results, x='time', ax=None, **kwargs):
#     """
#     Plots the source and sink terms for ice and liquid supersaturation evolution.
    
#     Args:
#         results (SimulationResults): The results object from the simulation.
#         ax (matplotlib.axes.Axes): The axes object to plot on.
#     """
#     if ax is None:
#         fig, ax = plt.subplots()
        
#     phases = []
#     if results.liquid_growth_results is not None and 'forcing_cooling' in results.liquid_growth_results:
#         phases.append((results.liquid_growth_results, 'Liquid', ':'))
#     if results.ice_growth_results is not None and 'forcing_cooling' in results.ice_growth_results:
#         phases.append((results.ice_growth_results, 'Ice', '-'))
        
#     if not phases:
#         ax.text(0.5, 0.5, 'No growth data to plot.', ha='center', va='center', style='italic')
#         ax.set_title("Growth Source & Sink Terms")
#         return

#     for res, label, style in phases:
#         if x in res:
#             x_vals = res[x]
#         elif x == 'temperature':
#             # interpolate temperature over time
#             x_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
#         else:
#             raise ValueError(f"Unknown x-axis variable '{x}' for growth sources/sinks plot.")
        
#         suffix = f" ({label})" if len(phases) > 1 else ""
        
#         ax.plot(x_vals, res['forcing_cooling'], label=f'Cooling Source{suffix}', color='blue', linestyle=style, **kwargs)
#         ax.plot(x_vals, res['forcing_mixing'], label=f'Mixing Term{suffix}', color='orange', linestyle=style, **kwargs)
#         ax.plot(x_vals, res['sink_microphysics'], label=f'Microphysical Sink{suffix}', color='red', linestyle=style, **kwargs)
#         ax.plot(x_vals, res['net_ds_dt'], label=f'Net Change (ds/dt){suffix}', color='black', linestyle=style, linewidth=2, **kwargs)
    
#     ax.axhline(0, color='k', linewidth=1, zorder=0)
    
#     if x == 'time':
#         ax.set_xlabel("Time (s)")
#         ax.set_xscale('log')
#     ax.set_ylabel("Rate of supersaturation change ($\\text{s}^{-1}$)")
#     ax.set_title("Growth Source and Sink Terms")
    
#     lengend_items = [Line2D([0], [0], color='blue', label='Cooling Source'),
#                      Line2D([0], [0], color='orange', label='Mixing Term'),
#                      Line2D([0], [0], color='red', label='Microphysical Sink'),
#                      Line2D([0], [0], color='black', linewidth=2, label='Net Change (ds/dt)'),]
#     ax.legend(handles=lengend_items, fontsize='small', loc='upper left')
#     ax.grid(True)
#     ax.set_yscale('symlog', linthresh=1e-1) # Use symlog for better visibility of small values
#     ax.set_ylim(-100, 100) # Set manual y-limits to handle potential infinities
def plot_growth_sources_sinks(results, x='time', ax=None, log_s=True, per_log_t=True,
                              linthresh=None, ylim=None, stys=None, **kwargs):
    """
    Source and sink terms for supersaturation evolution.

    log_s:     divide by S, giving d(lnS)/dt.
    per_log_t: multiply by t, giving d/d(ln t). Removes the 1/t decay carried by
               omega = beta/t, so all terms are O(beta) at late time. In these
               units the microphysics sink exceeds the forcings by ~1/epsilon.
    """
    from copy import deepcopy
    if ax is None:
        fig, ax = plt.subplots()

    phases = []
    if results.liquid_growth_results is not None and 'forcing_cooling' in results.liquid_growth_results:
        phases.append((results.liquid_growth_results, 'Liquid', '-', 'supersaturation_water'))
    if results.ice_growth_results is not None and 'forcing_cooling' in results.ice_growth_results:
        phases.append((results.ice_growth_results, 'Ice', '-', 'supersaturation_ice'))

    if not phases:
        ax.text(0.5, 0.5, 'No growth data to plot.', ha='center', va='center', style='italic')
        return

    for res, label, style, skey in phases:
        stys_phase = deepcopy(stys) if stys is not None else None
        if x in res:
            x_vals = res[x]
        elif x == 'temperature':
            x_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
        else:
            raise ValueError(f"Unknown x-axis variable '{x}'")

        scale = np.ones_like(res['time'])
        if per_log_t:
            scale = scale * res['time']
        if log_s:
            scale = scale / np.maximum(res[skey] + 1.0, 1e-9)

        suffix = f" ({label})" if len(phases) > 1 else ""
        for key, col, lab in [('forcing_cooling', 'blue', 'Cooling source'),
                              ('forcing_mixing', 'orange', 'Mixing term'),
                              ('sink_microphysics', 'red', 'Microphysical sink'),
                              ('net_ds_dt', 'black', 'Net change')]:
            if stys_phase is not None and len(stys_phase) > 0:
                sty = stys_phase.pop(0)
            else:
                sty = dict(color=col, linestyle=style)
            ax.plot(x_vals, res[key] * scale, **sty,
                    label=f'{lab}{suffix}', **kwargs)

    ax.axhline(0, color='k', zorder=0, linewidth=0.5)

    if x == 'time':
        ax.set_xlabel("Time (s)")
        ax.set_xscale('log')

    num = r"\mathrm{d}\ln S" if log_s else r"\mathrm{d}S"
    den = r"\mathrm{d}\ln t" if per_log_t else r"\mathrm{d}t"
    unit = "" if per_log_t else r" ($\mathrm{s}^{-1}$)"
    ax.set_ylabel(rf"${num}/{den}${unit}")

    legend_items = [Line2D([0], [0], color=stys[0]['color'], label='Cooling source'),
                    Line2D([0], [0], color=stys[1]['color'], label='Mixing term'),
                    Line2D([0], [0], color=stys[2]['color'], label='Microphysical sink'),
                    Line2D([0], [0], color=stys[3]['color'], linewidth=1, label='Net change')]
    ax.legend(handles=legend_items, fontsize='small', loc='lower left')
    ax.grid(True)
    ax.set_yscale('linear')
    ax.set_ylim(-2., 2.)
    # ax.set_yscale('symlog', linthresh=linthresh or (1e-3 if per_log_t else 1e-1))
    # ax.set_ylim(*(ylim or ((-100, 100))))# if not per_log_t else (-1e3, 1e3))))

def plot_growth_rate(results, x='time', ax=None, **kwargs):
    """
    Plots the particle radius growth rate (dr/dt).
    
    Args:
        results (SimulationResults): The results object from the simulation.
        ax (matplotlib.axes.Axes): The axes object to plot on.
    """
    if ax is None:
        fig, ax = plt.subplots()
        
    phases = []
    if results.liquid_growth_results is not None and 'radius' in results.liquid_growth_results:
        phases.append((results.liquid_growth_results, 'Liquid', '-'))
    if results.ice_growth_results is not None and 'radius' in results.ice_growth_results:
        phases.append((results.ice_growth_results, 'Ice', '-'))
        
    if not phases:
        ax.text(0.5, 0.5, 'No growth data to plot.', ha='center', va='center', style='italic')
        ax.set_title("Particle Growth Rate")
        return

    for res, label, style in phases:
        if x in res:
            x_vals = res[x]
        elif x == 'temperature':
            # interpolate temperature over time
            x_vals = np.interp(res['time'], results.mixing.t()[::-1], results.T[::-1])
        else:
            raise ValueError(f"Unknown x-axis variable '{x}' for growth rate plot.")
        
        # Calculate dr/dt using gradient
        # Radius is in meters, convert to microns for plotting? 
        # Usually growth rates are small. microns/s is good.
        dr_dt = np.gradient(res['radius'], res['time']) * 1e6 # um/s
        
        suffix = f" ({label})" if len(phases) > 1 else ""
        
        ax.plot(x_vals, dr_dt, label=f'Growth Rate{suffix}', linestyle=style, **kwargs)
    
    ax.axhline(0, color='k', linewidth=1, zorder=0)
    
    if x == 'time':
        ax.set_xlabel("Time (s)")
        ax.set_xscale('log')
    ax.set_ylabel("Growth Rate ($dr/dt$) ($\mu m \cdot s^{-1}$)")
    ax.set_title("Particle Growth Rate")
    ax.legend(fontsize='small')
    ax.grid(True)
    ax.set_yscale('symlog', linthresh=1e-3)


def plot_results(results, od_threshold=0.1):
    fig, axs = plt.subplots(3,2, figsize=(5,5), sharex='col', constrained_layout=True)
    plot_optical_depth(results, threshold=od_threshold, ax=axs[0,0])
    plot_growth_evolution(results, ax=axs[1,0])
    plot_growth_sources_sinks(results, ax=axs[2,0])
    plot_thermodynamics(results, ax=axs[0,1])
    axs[0,1].set_ylim(0, 50)
    plot_intersection(results, ax=axs[1,1])
    axs[2,1].remove()
    
    return fig, axs

def annotate_imshow_values(data_array, ax=None, fmt='.1f', **text_kwargs):
    """
    Annotate each cell of an imshow/heatmap with its value; supports numpy arrays and xarray.DataArray.
    """
    if ax is None:
        ax = plt.gca()

    # Determine data and coordinates
    if isinstance(data_array, xr.DataArray):
        data = data_array.values
        if data.ndim != 2:
            raise ValueError("annotate_imshow_values expects a 2D DataArray")
        ydim, xdim = data_array.dims[-2], data_array.dims[-1]
        x_vals = data_array[xdim].values if xdim in data_array.coords else np.arange(data.shape[1])
        y_vals = data_array[ydim].values if ydim in data_array.coords else np.arange(data.shape[0])
    else:
        data = np.asarray(data_array)
        if data.ndim != 2:
            raise ValueError("annotate_imshow_values expects a 2D array")
        x_vals = np.arange(data.shape[1])
        y_vals = np.arange(data.shape[0])

    default_text_kwargs = {'ha': 'center', 'va': 'center', 'color': 'black', 'fontsize': 9}
    final_text_kwargs = {**default_text_kwargs, **text_kwargs}

    rows, cols = data.shape
    for i in range(rows):
        for j in range(cols):
            value = data[i, j]
            if np.isnan(value):
                continue
            text_str = format(float(value), fmt)
            # Use coordinate positions for xarray; indices for numpy
            ax.text(x_vals[j], y_vals[i], text_str, **final_text_kwargs)
            
            
def karcher_intersection_plot(sim, ax=None, label_suffix='', **plot_kwargs):
    if ax is None:
        fig, ax = plt.subplots()
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    
    ax.plot(sim.mixing.s_w[sim.n_0_index:], sim.total_activated[sim.n_0_index:], label='$n_{{\\text{{w}}}}^{{(1)}}$ (Total activated droplets)'+label_suffix, **({'color':'C0'} | plot_kwargs))
    ax.plot(sim.mixing.s_w, sim.n_2_w, label='$n_{{\\text{{w}}}}^{{(2)}}$ (Number required to quench supersaturation forcing)'+label_suffix, **({'color':'C1'} | plot_kwargs))
    ax.set_xlabel("Water Supersaturation $S_\\text{{w}}$ (\%)")
    ax.set_ylabel("Droplet Number Concentration $n_\\text{{w}}$ ($m^{-3}$)")
    ax.legend(fontsize='small')