# %%
from transitrails.paths import OUTPUT_DIR
from arguslib import MapInstrument, Camera, UndistortedCamera, AutomaticADSBAircraftInterface, CameraArray
from arguslib.misc.plotting import TimestampedFigure, plot_range_rings
import matplotlib.pyplot as plt
import datetime as dt
import numpy as np


# %%
map = MapInstrument.from_config('chilbolton_and_sirta')
map.show_ocean = False
map.show_land = False
cam = Camera.from_config("SIRTA", "srf02-01")
cam_undistorted = UndistortedCamera.from_config("SIRTA", "srf02-01")
# cobalt_array = CameraArray.from_config("COBALTArray")
cobalt_array = CameraArray(
    [Camera.from_config("COBALT","5-1"),Camera.from_config("COBALT","5-3"),Camera.from_config("COBALT","5-4"),Camera.from_config("COBALT","3-8"),], (2,3)
)
aci = AutomaticADSBAircraftInterface(map)

# %%

from pathlib import Path
import pandas as pd
from transitrails.camera.aircraft_camera import get_aircraft_camera
from transitrails.camera.load_detection_data import read_monthly_data
from transitrails.camera.load_image_data import load_image_data
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
import matplotlib.pyplot as plt
from arguslib import UndistortedCamera, AutomaticADSBAircraftInterface

year = 2025
month = 1
ds_sirta = load_image_data("srf02-01")
ds_sirta_first_index_of_month = ds_sirta.index[
    (ds_sirta.time.dt.month == month).compute()
].values[0]

first_indices = dict(zip(range(1,13), [ds_sirta.index[
    (ds_sirta.time.dt.month == m).compute()
].values[0] for m in range(1,13)]))

outdir = OUTPUT_DIR

df_met = pd.read_parquet(outdir / "detection_meteorology_sirta_xarray.pq")
# df_measurements = read_monthly_data(outdir, "measurements20251118T1102_sirta_")
df_measurements = pd.read_parquet(OUTPUT_DIR / "measured_detections_sirta_xarray.pq")
df = df_measurements.merge(
    df_met, on=["icao", "time"], how="left", suffixes=("", "_met")
)


# df['image_index'] = df.image_index + df.date.dt.month.map(first_indices)

df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
df["p_i_sat"] = p_i_0_murphy_koop(df.t)
df["rhi"] = df.p_wv / df.p_i_sat
# %%
# to_plot = df.loc[126]
icao_to_plot = "407574"
time_to_plot = dt.datetime(2024,12,27,8,12,2)




# %% Original - advected all fliaghts. add original to final plot
dtime = time_to_plot
# fig, ax_dict = plt.subplot_mosaic("aabc\naadd", figsize=(5,2.5), layout='compressed', FigureClass=TimestampedFigure, timestamp=dtime, height_ratios=[2,1])

# aci.camera = map
# ax_dict['a'] = aci.show(dtime, replace_ax=ax_dict['a'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.2), wind_filter=10))
# aci.plot_trails(dtime, ax=ax_dict['a'], tlen=30*60, winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
# plot_range_rings(map, cam, dtime, ax=ax_dict['a'], ranges=[10])
# plot_range_rings(map, cam, dtime, ax=ax_dict['a'], ranges=[20], ls=':')
# plot_range_rings(map, cobalt_array, dtime, ax=ax_dict['a'], ranges=[10], c='C0')
# plot_range_rings(map, cobalt_array, dtime, ax=ax_dict['a'], ranges=[20], ls=':', c='C0')
# aci.camera = cam
# aci.show(dtime, ax=ax_dict['b'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3), wind_filter=10))
# aci.plot_trails(dtime, ax=ax_dict['b'], tlen=30*60, winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
# aci.camera = cam_undistorted
# aci.show(dtime, ax=ax_dict['c'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3), wind_filter=10))
# aci.plot_trails(dtime, ax=ax_dict['c'], tlen=30*60, winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])

# # aci.show(dt.datetime(2025,5,1,8,30), ax=ax_dict['d'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3)))
# # aci.show(dt.datetime(2025,5,1,9,0), ax=ax_dict['e'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3)))

# from transitrails.camera.load_image_data import index_trail
# cam_acft = get_aircraft_camera(dtime, aci, icao_to_plot)
# # img = ds_sirta.isel(index=to_plot["image_index"]).compute()
# img = index_trail(ds_sirta, icao_to_plot, dtime)

# aci.camera = cam_acft
# ax_dict['d'].imshow(img.image)
# aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, winds="aircraft", wind_filter=10, plot_kwargs=dict(lw=.5, color='k', alpha=.3))
# aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
# aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, advection_winds="none", plot_kwargs=dict(color='r', lw=1, alpha=0.5), icao_include=[icao_to_plot])
# plot_range_rings(cam_acft, cam, dtime, ax=ax_dict['d'], ranges=[10])
# plot_range_rings(cam_acft, cam, dtime, ax=ax_dict['d'], ranges=[20], ls=':')


# ax_dict['b'].set_title("All-sky camera image")
# ax_dict['c'].set_title("Undistorted image")
# ax_dict['d'].set_title("Extracted contrail image") 
# # ax_dict['e'].set_title("09:00 UTC")
# for char in 'bcd':
#     ax_dict[char].set_xlabel("")
#     ax_dict[char].set_ylabel("")
#     ax_dict[char].set_xticks([])
#     ax_dict[char].set_yticks([])

# # dont label right or top axes of the map
# gl = ax_dict['a'].gridlines()
# gl.xlabels_top = False
# gl.ylabels_right = False
# ax_dict['a'].set_title(dtime.strftime("%Y-%m-%d %H:%M UTC"))
# ax_dict['d'].set_xticks([455], [""])
# ax_dict['d'].set_yticks([55], [""])


# fig.savefig("paper/output/fig03.pdf")

# %%
from transitrails.camera.load_image_data import index_trail
fig, ax_dict = plt.subplot_mosaic("abc\nadd\naxx", figsize=(12.5/2.54,6/2.54), constrained_layout=True, FigureClass=TimestampedFigure, timestamp=dtime, height_ratios=[2,1,.3], width_ratios=[3,2,2])

aci.camera = map
ax_dict['a'] = aci.show(dtime, replace_ax=ax_dict['a'], tlen=30*60,advection_winds="none", trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.2), wind_filter=10))
aci.plot_trails(dtime, ax=ax_dict['a'], tlen=30*60, advection_winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
aci.plot_trails(dtime, ax=ax_dict['a'], tlen=30*60, advection_winds="none", plot_kwargs=dict(color='r', lw=1, alpha=0.5), icao_include=[icao_to_plot])
plot_range_rings(map, cam, dtime, ax=ax_dict['a'], ranges=[10])
plot_range_rings(map, cam, dtime, ax=ax_dict['a'], ranges=[20], ls=':')
plot_range_rings(map, cobalt_array, dtime, ax=ax_dict['a'], ranges=[10], c='C0')
plot_range_rings(map, cobalt_array, dtime, ax=ax_dict['a'], ranges=[20], ls=':', c='C0')
aci.camera = cam
aci.show(dtime, ax=ax_dict['b'], tlen=30*60, advection_winds="none", trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3), wind_filter=10), add_range_rings=False)
aci.plot_trails(dtime, ax=ax_dict['b'], tlen=30*60, advection_winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
aci.plot_trails(dtime, ax=ax_dict['b'], tlen=30*60, advection_winds="none", plot_kwargs=dict(color='r', lw=1, alpha=0.5), icao_include=[icao_to_plot])
aci.camera = cam_undistorted
aci.show(dtime, ax=ax_dict['c'], tlen=30*60, advection_winds="none", trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3), wind_filter=10), add_range_rings=False)
aci.plot_trails(dtime, ax=ax_dict['c'], tlen=30*60, advection_winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
aci.plot_trails(dtime, ax=ax_dict['c'], tlen=30*60, advection_winds="none", plot_kwargs=dict(color='r', lw=1, alpha=0.5), icao_include=[icao_to_plot])

# aci.show(dt.datetime(2025,5,1,8,30), ax=ax_dict['d'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3)))
# aci.show(dt.datetime(2025,5,1,9,0), ax=ax_dict['e'], tlen=30*60, trail_kwargs=dict(plot_kwargs=dict(lw=.5, color='k', alpha=.3)))

cam_acft = get_aircraft_camera(dtime, aci, icao_to_plot)
# img = ds_sirta.isel(index=to_plot["image_index"]).compute()
img = index_trail(ds_sirta, icao_to_plot, dtime)
aci.camera = cam_acft
ax_dict['d'].imshow(img.image)
aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, advection_winds="none", wind_filter=10, plot_kwargs=dict(lw=.5, color='k', alpha=.3))
aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, advection_winds="aircraft", wind_filter=10, plot_kwargs=dict(color='r', lw=1, alpha=0.5, ls='--'), icao_include=[icao_to_plot])
aci.plot_trails(dtime, ax=ax_dict['d'], tlen=30*60, advection_winds="none", plot_kwargs=dict(color='r', lw=1, alpha=0.5), icao_include=[icao_to_plot])


plot_range_rings(cam, cam, dtime, ax=ax_dict['b'], ranges=[10])
plot_range_rings(cam, cam, dtime, ax=ax_dict['b'], ranges=[20], ls=':')

plot_range_rings(cam_undistorted, cam, dtime, ax=ax_dict['c'], ranges=[10])
plot_range_rings(cam_undistorted, cam, dtime, ax=ax_dict['c'], ranges=[20], ls=':')

plot_range_rings(cam_acft, cam, dtime, ax=ax_dict['d'], ranges=[10])
plot_range_rings(cam_acft, cam, dtime, ax=ax_dict['d'], ranges=[20], ls=':')

ax_dict['b'].set_aspect('equal')
ax_dict['c'].set_aspect('equal')
ax_dict['d'].set_aspect('equal')



# ax_dict['b'].set_title("All-sky camera image")
# ax_dict['c'].set_title("Undistorted image")
# ax_dict['d'].set_title("Extracted contrail image") 
# ax_dict['e'].set_title("09:00 UTC")
for char in 'bcd':
    ax_dict[char].set_xlabel("")
    ax_dict[char].set_ylabel("")
    ax_dict[char].set_xticks([])
    ax_dict[char].set_yticks([])

# dont label right or top axes of the map
gl = ax_dict['a'].gridlines()
gl.xlabels_top = False
gl.ylabels_right = False

ax_dict['a'].set_title(dtime.strftime("%Y-%m-%d %H:%M UTC"))
ax_dict['d'].set_xticks([455], [""])
ax_dict['d'].set_yticks([55], [""])
ax_dict['x'].axis('off')
from matplotlib.lines import Line2D
fig.legend([
    Line2D([0],[0], color='r', lw=1, ls='--'), 
    Line2D([0],[0], color='C0', lw=1),
    Line2D([0],[0], color='C1', lw=1),
    Line2D([0],[0], color='k', lw=0.2),
    Line2D([0],[0], color='r', lw=1),
    Line2D([0],[0], color='C0', lw=1, ls=':'),
    Line2D([0],[0], color='C1', lw=1, ls=':'),
], [
    "Advected flight track", 
    "COBALT camera (10 km radius)",
    "SIRTA camera (10 km radius)",
    "30~min flight tracks (unadvected)",
    "Target flight track",
    "COBALT camera (20 km radius)",
    "SIRTA camera (20 km radius)",
], loc='lower right', ncol=2, fontsize='x-small'
)

ax_dict['a'].set_title('(a)', loc='left', fontsize='small')
ax_dict['b'].set_title('(b)', loc='left', fontsize='small')
ax_dict['c'].set_title('(c)', loc='left', fontsize='small')
ax_dict['d'].set_title('(d)', loc='left', fontsize='small')
ax_dict['c'].set_box_aspect(1)
ax_dict['b'].set_box_aspect(1)

fig.savefig("paper/output/fig03_advection_alt.pdf")


# %%

# %%
