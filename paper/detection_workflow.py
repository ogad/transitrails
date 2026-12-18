# %%

from matplotlib.lines import Line2D
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import pandas as pd

from arguslib.aircraft import AutomaticADSBAircraftInterface
from arguslib.misc.plotting import TimestampedFigure
from arguslib.camera import UndistortedCamera
from transitrails.camera.aircraft_camera import get_aircraft_camera
from transitrails.camera.load_image_data import load_image_data, index_trail
import xarray as xr
# %%
ds_sirta = load_image_data("srf02-01")

# %%
# icao, date_str = "ab5365", "2024-12-20"
icao, date_str = "407574", "2024-12-27"
cross_section_y = 150

ds_im = index_trail(ds_sirta, icao, pd.Timestamp(date_str).to_pydatetime())
ds_im = ds_im.copy()
ds_im['x'] = (ds_im.x - 55).compute()
ds_im['y'] = (455 - ds_im.y).compute()

# da_luminance_weighting = xr.DataArray(
#     np.array([0.2126, 0.7152, 0.0722]),
#     dims=["color"],
#     coords={"color": ["r", "g", "b"]}
# )
intensity_channel = 1  # green channel

cam = UndistortedCamera.from_config("SIRTA", "srf02-01")
aci = AutomaticADSBAircraftInterface(cam, icaos=[icao])
time = pd.Timestamp(ds_im.time.values).to_pydatetime()
aci.load_flight_data(time, wind_filter=10)

cam_acft = get_aircraft_camera(time, aci, icao)
aci.camera = cam_acft


# plot the local and global peaks at each sampled point.
# --- New Code for ax_dict['d'] ---
sample_step = 3
half_width = 7
noise_quantile = 1-1/(2*7)

# fig, ax = plt.subplots(3,2, figsize=(12.5/2.54, 8/2.54), constrained_layout=True, height_ratios=[1,1,2], width_ratios=[2,1], FigureClass=TimestampedFigure, timestamp=time)
# fig = plt.figure(figsize=(12.5/2.54, 8/2.54), constrained_layout=True, FigureClass=TimestampedFigure, timestamp=time)
fig, ax_dict = plt.subplot_mosaic("""
                             aac
                             bbc
                             dde
                             dde
                             """,figsize=(12.5/2.54, 8/2.54), constrained_layout=True, FigureClass=TimestampedFigure, timestamp=time, height_ratios=[1,1,1,.5]
                             )

ax_dict["a"].imshow(ds_im.image)
ax_dict["a"].set_yticks([])
ax_dict["a"].set_xticks([])

# ds_im = index_trail(ds_sirta, "4ba94e", dt.datetime(2025,1,3))
ax_dict['b'].imshow(ds_im.image)#, extent=[455, -55, -55, 55])
ax_dict['b'].set_yticks([55-half_width,55+half_width], ['', ''])
ax_dict['b'].set_xticks([455, 355, 255, 155, 55], [0, 100, 200, 300, 400])
aci.plot_trails(time, ax_dict['b'], tlen=300, color_icao=False, plot_kwargs=dict(color='r', ls='--', lw=.5))
aci.plot_trails(time, ax_dict['b'], tlen=300, color_icao=False, advection_winds='none', plot_kwargs=dict(color='r', lw=.5))
ax_dict['b'].axvline(455-cross_section_y, color='blue', lw=.5)

ax_dict['c'].plot(
    ds_im.x.values,
    # (ds_im.image.sel(y=cross_section_y)**2).sum('color')**0.5,
    # ds_im.image.sel(y=cross_section_y, method='nearest') @ da_luminance_weighting,
    ds_im.image.isel(color=intensity_channel).sel(y=cross_section_y, method='nearest'),
    color='b',
    label="Cross-section at z={} px".format(cross_section_y)
)
ax_dict['c'].axvline(-half_width, color='k', lw=.5, linestyle='--')
ax_dict['c'].axvline(half_width, color='k', lw=.5, linestyle='--')

# y_sample = (ds_im.image.sel(y=cross_section_y)**2).sum('color')**0.5
# y_sample = ds_im.image.sel(y=cross_section_y, method='nearest') @ da_luminance_weighting
y_sample = ds_im.image.isel(color=intensity_channel).sel(y=cross_section_y, method='nearest')
y_sample_near_contrail = y_sample[55-half_width:55+half_width+1]
y_sample_far = np.concatenate([y_sample[:55-half_width], y_sample[55+half_width+1:]])
x_values = ds_im.x.values
x_sample = x_values[55-half_width:55+half_width+1]
x_outside = np.concatenate([x_values[:55-half_width], x_values[55+half_width+1:]])
# need to do fit as below.
M = np.vstack([x_outside**2, x_outside, np.ones_like(x_outside)]).T
opt_params, _, _, _ = np.linalg.lstsq(M, y_sample_far, rcond=None)
y_fit_outside = M @ opt_params
y_fit_near = np.vstack([x_sample**2, x_sample, np.ones_like(x_sample)]).T @ opt_params

global_peak = (y_sample_near_contrail.max(), np.array([0,0,1]) @ opt_params)
local_peak = (y_sample_near_contrail.max(), np.nanmedian(y_sample_near_contrail.values))

residuals = y_sample_far - y_fit_outside
noise_level = np.nanquantile(
    np.abs(residuals), noise_quantile
)


ax_dict['c'].plot(x_outside, y_fit_outside, '-', color='black', label='Quadratic fit to outside data', lw=.5)
ax_dict['c'].errorbar(-3, global_peak[1], yerr=((0,),(global_peak[0]-global_peak[1],)), color='C1', label='Peak against background', capsize=2, lw=1)
ax_dict['c'].errorbar(3, local_peak[1], yerr=((0,),(local_peak[0]-local_peak[1],)), color='C2', label='Local peak', capsize=2, lw=1)
ax_dict['c'].fill_between(x_outside, y_fit_outside, y_fit_outside + 2*noise_level, color='gray', alpha=0.5, label='2x Noise level')
ax_dict['c'].set_xlabel('Cross-track distance (px)')
ax_dict['c'].set_ylabel('Green channel intensity')

legend_handlers, legend_labels = ax_dict['c'].get_legend_handles_labels()
extras = [Line2D([0], [0], color='red', lw=1, label='Flight track'), Line2D([0], [0], color='red', lw=1, ls='--', label='Advected flight track')]
ax_dict['c'].legend(
    handles=extras + legend_handlers,
    labels=[e.get_label() for e in extras] + legend_labels ,
    loc='upper left', bbox_to_anchor=(0.0,-0.2), fontsize='small')
ax_dict['c'].get_legend().set_in_layout(False)


pad = ds_im.sizes["x"] // 2
neg_x_extension = ds_im.sizes["y"] - 2 * pad
y_positions = np.arange(neg_x_extension + pad, -pad, -sample_step)



# Sampling
# output_im = ((ds_im.image**2).sum('color')**0.5).sel(y=y_positions, method="nearest").values
# output_im = (ds_im.image @ da_luminance_weighting).sel(y=y_positions, method="nearest").values
output_im = ds_im.image.isel(color=intensity_channel).sel(y=y_positions, method="nearest").values

# Prepare 2d arrays for vectorized fitting
x_values_2d = ds_im.x.values.reshape(-1, 1).repeat(len(y_positions), axis=1)

# Mask for near-trail (exclusion) region
near_trail_mask = np.abs(x_values_2d) <= half_width

# Fit Logic - Fit quadratic to background (outside trail)
x_fit = x_values_2d[~near_trail_mask].reshape(-1, len(y_positions))
y_fit = output_im[~near_trail_mask].reshape(-1, len(y_positions))

M_full = np.vstack(
    [x_fit[:, 0] ** 2, x_fit[:, 0], np.ones_like(x_fit[:, 0])]
).T

opt_params_full, _, _, _ = np.linalg.lstsq(M_full, y_fit, rcond=None)

# Calculate expected background in the trail region
x_trail_mean = x_values_2d[near_trail_mask].reshape(-1, len(y_positions)).mean(axis=0)
in_trail_expected = (
    opt_params_full[0] * x_trail_mean**2
    + opt_params_full[1] * x_trail_mean
    + opt_params_full[2]
)

# Calculate actual peak values
y_near = output_im[near_trail_mask].reshape(-1, len(y_positions))
in_trail_values = y_near.max(axis=0)

peak_heights_full = in_trail_values - in_trail_expected
peak_heights_local = in_trail_values - np.nanmedian(y_near,axis=0)

# Calculate noise level from residuals
residuals_full = y_fit - (M_full @ opt_params_full)
noise_level_full = np.nanquantile(np.abs(residuals_full), 0.9)

# Plotting
ax_dict['d'].plot(y_positions, peak_heights_full, color='C1', lw=1, label='Peak height')
ax_dict['d'].plot(y_positions, peak_heights_local, color='C2', lw=1, label='Local peak height')
# ax_dict['d'].axhline(2*noise_level_full, color='gray', linestyle='-', lw=1, label='Detection threshold')
ax_dict['d'].fill_between(
    y_positions,
    0, 2*noise_level_full, color='gray', alpha=0.5, label='Detection threshold')

# Align x-axis with image in 'b'
ax_dict['d'].set_xlim(455, -55)
# ax_dict['d'].set_xticks([455, 355, 255, 155, 55], [0, -100, -200, -300, -400])
# ax_dict['d'].legend()
ax_dict['d'].set_ylabel("Green channel intensity difference")
ax_dict['d'].set_ylim(bottom=0)

ax_dict["e"].remove()
ax_dict['a'].set_title('(a)', loc='left', fontsize='small')
ax_dict['b'].set_title('(b)', loc='left', fontsize='small')
ax_dict['c'].set_title('(c)', loc='left', fontsize='small')
ax_dict['d'].set_title('(d)', loc='left', fontsize='small')


# %%
fig.savefig("paper/output/fig04.pdf")
# %%



# %%
