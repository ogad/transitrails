# %%
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import pandas as pd
import xarray as xr
from arguslib import AutomaticADSBAircraftInterface
from tqdm import tqdm
from transitrails.camera.load_detection_data import read_monthly_data


for camera in ['5-1', '5-3', '5-4']:
    print(f"Processing camera COBALT_{camera}")
    # df = read_monthly_data(OUTPUT_DIR, "detections_sirta")
    ds_dets = xr.open_mfdataset(
        # "jobs/output/detections_sirta_*.nc",
        str(OUTPUT_DIR / f"detections_cobalt_{camera}_*.nc"),
        preprocess=lambda ds: ds.drop_vars("index"),
        combine="nested",
        concat_dim="index",
    )
    # df["date"] = pd.to_datetime(df["date"])
    ds_dets = ds_dets.where((~ds_dets.flag_rejected).compute(), drop=True)
    df = ds_dets[['icao', 'time']].to_dataframe()
    df = df.sort_values("time")

    df = df[["icao", "time"]]

    # aci = AutomaticADSBAircraftInterface.from_campaign("SIRTA", "srf02-01")
    aci = AutomaticADSBAircraftInterface.from_campaign("COBALT", camera)

    lats = []
    lons = []
    alt_baros = []
    for icao, dtime in tqdm(df.itertuples(index=False), total=len(df)):
        dtime = dtime.to_pydatetime()
        aci.load_flight_data(dtime)
        lon, lat, alt_baro = aci.fleet.aircraft[icao].pos.interpolate_position(
            dtime, alt_var="alt_baro"
        )
        # print(
        #     f"Got position for {icao} at {dtime}: {lat:.3f}, {lon:.3f}, {alt_baro:.0f} ft"
        # )
        lats.append(lat)
        lons.append(lon)
        alt_baros.append(alt_baro)

    df["lat"] = lats
    df["lon"] = lons
    df["alt_baro"] = alt_baros
    # df.to_parquet(OUTPUT_DIR / f"detection_positions_sirta_xarray.pq")
    df.to_parquet(OUTPUT_DIR / f"detection_positions_cobalt_{camera}_xarray.pq")


# %%
