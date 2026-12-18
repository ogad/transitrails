# %%
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import sys
import pandas as pd
from shapely import length
import xarray as xr
from arguslib import AutomaticADSBAircraftInterface, UndistortedCamera
from tqdm import tqdm
from transitrails.camera.aircraft_camera import get_aircraft_camera
from transitrails.camera.load_detection_data import read_monthly_data
import numpy as np

# df = read_monthly_data(OUTPUT_DIR, "detections_sirta")

# cam = "COBALT_5-4"
# campaign = cam.split("_")[0]
# cam_id = cam.split("_")[1]

# parse cli args
campaign = sys.argv[1]  # "SIRTA" or "COBALT"
cam_id = sys.argv[2]  # e.g. "srf02-01" or "3-7" etc.

dets_path = str(OUTPUT_DIR / f"detections_{campaign.lower()}_{cam_id}_*.nc")
    
    
pads = {
    "SIRTA": 55,
    "COBALT": 100,
}
neg_y_extensions = {
    "SIRTA": 400,
    "COBALT": 1000,
}

ds_dets = xr.open_mfdataset(
    # "jobs/output/detections_sirta_*.nc",
    # "jobs/output/detections_cobalt_*.nc",
    dets_path,
    preprocess=lambda ds: ds.drop_vars("index"),
    combine="nested",
    concat_dim="index",
)
# df["date"] = pd.to_datetime(df["date"])
ds_dets = ds_dets.where((~ds_dets.flag_rejected).compute(), drop=True)
df = ds_dets[['icao', 'time']].to_dataframe()
df = df.sort_values("time")

df = df[["icao", "time"]]

# %%
# cam = UndistortedCamera.from_config("SIRTA", "srf02-01")
# cam = UndistortedCamera.from_config("COBALT", "3-7")
cam = UndistortedCamera.from_config(campaign, cam_id)
aci = AutomaticADSBAircraftInterface(cam)

contrail_lifetimes_s = []
contrail_length_km = []
for icao, dtime in tqdm(df.itertuples(index=False), total=len(df)):
    dtime = dtime.to_pydatetime()
    aci.load_flight_data(dtime)
    # cam_acft = get_aircraft_camera(dtime, aci, icao)
    cam_acft = get_aircraft_camera(dtime, aci, icao, pad_px=pads[campaign], neg_x_extension_px=neg_y_extensions[campaign])
    
    det = ds_dets.where(((ds_dets.time == np.datetime64(dtime)) & (ds_dets.icao == icao)).compute(), drop=True).isel(index=0)
    y_positions = det["y"].values
    trail_mask = det["trail_mask"].values.astype(bool)
    start_y_idx = y_positions[trail_mask].min()
    end_y_idx = y_positions[trail_mask].max()
    
    # try:
    trail_positions, age_s = aci.get_trail_positions(dtime, tlen=300, winds="aircraft", wind_filter=10, include_time=True)[icao]
    # except KeyError:
    #     # Somehow this happens for cobalt. Skip these contrails.
    #     contrail_lifetimes_s.append(np.nan)
    #     contrail_length_km.append(np.nan)
    #     continue
    trail_py, trail_px = cam_acft.target_pix(trail_positions).T
    
    interp_age = np.interp(
        # 455 - y_positions[trail_mask] + start_y_idx,
        pads[campaign] + neg_y_extensions[campaign] - y_positions[trail_mask] + start_y_idx,
        trail_py,
        age_s,
        left=np.nan,
        right=np.nan,
    )
    
    trail_e, trail_a, trail_dists = trail_positions[-1].target_ead(trail_positions).T
    trail_dists_km = trail_dists
    
    interp_length_km = np.interp(
        # 455 - y_positions[trail_mask] + start_y_idx,
        pads[campaign] + neg_y_extensions[campaign] - y_positions[trail_mask] + start_y_idx,
        trail_py,
        trail_dists_km,
        left=np.nan,
        right=np.nan,
    )
    
    age_at_end_s = interp_age[0]
    length_at_end_km = interp_length_km[0]
    # contrail_lengths_px.append(end_y_idx - start_y_idx)
    contrail_lifetimes_s.append(age_at_end_s)
    contrail_length_km.append(interp_length_km[0])
    # print("done")
    # nan_terminated.append(False)
    # failed_detection.append(False)
df["contrail_length_px"] = ds_dets.y.where(ds_dets.trail_mask).max('y') - ds_dets.y.where(ds_dets.trail_mask).min('y')
df["contrail_lifetime_s"] = contrail_lifetimes_s
df["contrail_length_km"] = contrail_length_km
    
# df.to_parquet(OUTPUT_DIR / f"measured_detections_sirta_xarray.pq")
df.to_parquet(OUTPUT_DIR / f"measured_detections_{campaign.lower()}_{cam_id}_xarray.pq")


# %%
