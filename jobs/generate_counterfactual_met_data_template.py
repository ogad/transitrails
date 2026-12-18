# %%
"""Sample the 'all flights' counterfactual: aircraft positions for a random
sample of overpass images, to be sent to JASMIN for ERA5 (137-level) q/t/u/v.

The sample must come from the same images as the detections it is compared
against: every camera at the site, over the same period. Drawing a plain
random sample from the pooled images gives each camera and month weight in
proportion to its image count, matching the numerator of the detection rates.

An earlier COBALT counterfactual was drawn from camera 3-7 only (Mar-Oct 2025,
because of its dirty-optics period); that version is kept in
output/archive/*_cobalt_3-7only*.pq.
"""
from transitrails.paths import OUTPUT_DIR
import functools
from pathlib import Path
import numpy as np
import pandas as pd
import arguslib.aircraft.fleet as _fleet

# Since the 2026-04 Fleet rewrite, Fleet.load_output builds COBALTFlightLocs
# without passing its `variables`, so only lon/lat/alt_geom get loaded. Ask
# for alt_baro explicitly: JASMIN converts it to pressure for the ERA5 lookup.
_fleet.COBALTFlightLocs = functools.partial(
    _fleet.COBALTFlightLocs, data_vars=["alt_baro"]
)
from arguslib import AutomaticADSBAircraftInterface  # noqa: E402
from tqdm import tqdm

from transitrails.camera.load_image_data import load_image_data

SITE = "COBALT"  # or "SIRTA"
CAMERAS = {"COBALT": ["3-7", "5-1", "5-3", "5-4"], "SIRTA": ["srf02-01"]}[SITE]
START = np.datetime64("2024-11-01T00:00")  # inclusive
END = np.datetime64("2025-11-01T00:00")  # exclusive
N_SAMPLES = 10_000
SEED = 42

frames = []
for cam in CAMERAS:
    ds = load_image_data(cam)
    frames.append(
        pd.DataFrame(
            {
                "camera": cam,
                "icao": ds["icao"].values,
                "date": pd.to_datetime(ds["time"].values),
            }
        )
    )
df_all = pd.concat(frames, ignore_index=True)
df_all = df_all[(df_all.date >= START) & (df_all.date < END)]
print(f"{len(df_all)} {SITE} images in [{START}, {END}):")
print(df_all.camera.value_counts().sort_index().to_string())

df = df_all.sample(N_SAMPLES, random_state=SEED)
df = df.sort_values("date").reset_index(drop=True)
print("Sampled per camera:")
print(df.camera.value_counts().sort_index().to_string())
print("Sampled per month:")
print(df.date.dt.to_period("M").value_counts().sort_index().to_string())


# %%
df["lat"] = np.nan
df["lon"] = np.nan
df["alt_baro"] = np.nan
for cam, idx in df.groupby("camera").groups.items():
    aci = AutomaticADSBAircraftInterface.from_campaign(SITE, cam)
    loaded_day = None
    for i in tqdm(idx, desc=cam):
        icao, dtime = df.at[i, "icao"], df.at[i, "date"].to_pydatetime()
        try:
            # load_flight_data re-reads the day's file on every call; rows
            # are date-sorted, so load each day once.
            if dtime.date() != loaded_day:
                loaded_day = None
                aci.load_flight_data(dtime)
                loaded_day = dtime.date()
            lon, lat, alt_baro = aci.fleet.interpolate_position(
                icao, dtime, alt_var="alt_baro"
            )
        except Exception as e:
            print(f"Position lookup failed for {cam} {icao} at {dtime}: {e!r}")
            continue
        df.loc[i, ["lat", "lon", "alt_baro"]] = [lat, lon, alt_baro]

failed = df[["lat", "lon", "alt_baro"]].isna().any(axis=1)
print(f"Dropping {failed.sum()} samples with no position.")
df = df[~failed].reset_index(drop=True)

# The JASMIN extraction carries extra columns through, so keep the camera
# (needed for per-camera quantities such as sun elevation).
df[["icao", "date", "lat", "lon", "alt_baro", "camera"]].to_parquet(
    OUTPUT_DIR / f"counterfactual_positions_{SITE.lower()}.pq"
)


# %%
