"""Ceilometer cloud classification, shared by the stratified sampler, the
stratified analysis (Table 3) and paper/ceilometer_response.py (Table 2, Fig. 3).

Cloud is judged by the lowest *cloud base* in the hour around each detection
attempt (hourly minimum): an hour is cloud-free if no cloud base was measured,
or the lowest one is above CLOUD_FREE_ABOVE_M.

  * SIRTA: Lufft CHM15k cloud_base_height (15 km range).
  * COBALT: LIDARNET Boscombe Down lowest cloud base (7.6 km range); hours
    failing QC are treated as missing (i.e. cloud-free), as in paper/ceilometer_response.py.

Note: the CHM15k also reports a *vertical visibility*, which is empty under
most mid- and high-level cloud. It was used for SIRTA in the 2025 and first
2026 stratified samples by mistake (see sirta_vertical_visibility).
"""
from transitrails.paths import OUTPUT_DIR, RAW_DIR
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

CLOUD_FREE_ABOVE_M = 15000

SIRTA_CHM15K_DIR = RAW_DIR / "ceilometer/sirta/sirta-lufft-chm15k_B"
LIDARNET_DIR = RAW_DIR / "lidarnet_low_cloud/boscombe-down"


def _require(files, folder):
    """Raise a clear error when the raw ceilometer files are not in RAW_DIR."""
    if not files:
        raise FileNotFoundError(
            f"No ceilometer files in {folder}. The ceilometer data are not "
            "redistributed with this project; obtain them from the data provider "
            "and place them there (see transitrails.paths)."
        )
    return files


def lidarnet_cloud_base():
    """COBALT: lowest cloud base (m) per LIDARNET record; NaN = none or QC fail."""
    files = _require(sorted(LIDARNET_DIR.glob("*.pq")), LIDARNET_DIR)
    v = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    v = v.sort_values("time")
    vals = (v["lowest_cloud_km"] * 1000).where(v["qc_flag"] == 0, np.nan)
    return xr.DataArray(vals.values, coords={"time": pd.to_datetime(v["time"].values)}, dims="time")


def sirta_cloud_base(cache=OUTPUT_DIR / "sirta_chm15k_cloud_base_hourly_min_2024-2025.nc"):
    """SIRTA: CHM15k lowest cloud base (m), hourly minimum, as paper/ceilometer_response.py.
    Cached after the first build from the raw files."""
    cache = Path(cache)
    if cache.exists():
        return xr.load_dataarray(cache)
    files = _require(_sirta_files(), SIRTA_CHM15K_DIR)
    cbh = xr.concat(
        [xr.open_dataset(f).cloud_base_height.isel(layer=0).load() for f in files], dim="time"
    ).sortby("time")
    cbh = cbh.where(cbh.time.dt.year.isin([2024, 2025]), drop=True).resample(time="1h").min()
    cbh.name = "cloud_base_height"
    cbh.to_netcdf(cache)
    return cbh


def _sirta_files():
    return sorted(f for y in [2024, 2025] for f in (SIRTA_CHM15K_DIR / str(y)).glob("*.nc"))


def sirta_vertical_visibility(cache=OUTPUT_DIR / "ceilometer_vis_2024-2025.nc"):
    """SIRTA CHM15k vertical visibility, hourly minimum (m). NOT a cloud-base
    product; kept only to reproduce the earlier, mistaken stratification.
    Cached after the first build from the raw files."""
    cache = Path(cache)
    if cache.exists():
        return xr.load_dataset(cache).vertical_visibility
    files = _require(_sirta_files(), SIRTA_CHM15K_DIR)
    ds = xr.open_mfdataset([str(f) for f in files], combine="by_coords")
    vis = ds.vertical_visibility.resample(time="1h").min().load()
    vis.to_netcdf(cache)
    return vis


def cloud_base(site):
    """Hourly or per-record lowest cloud base series for 'sirta' or 'cobalt'."""
    return sirta_cloud_base() if site.lower() == "sirta" else lidarnet_cloud_base()


def lookup(series, times):
    """Value for the hour (rounded) of each time; NaN where there is none."""
    hours = pd.to_datetime(np.asarray(times)).round("h")
    s = pd.Series(series.values, index=pd.to_datetime(series.time.values))
    s = s[~s.index.duplicated()]
    return s.reindex(hours).to_numpy()


def is_cloudy(site, times, series=None):
    """True where a cloud base below CLOUD_FREE_ABOVE_M was measured in the hour."""
    v = lookup(cloud_base(site) if series is None else series, times)
    return pd.notnull(v) & (np.nan_to_num(v, nan=np.inf) < CLOUD_FREE_ABOVE_M)
