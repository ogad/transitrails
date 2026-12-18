# --- Image Data Loading ---
from transitrails.paths import RAW_DIR
from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
import datetime as dt
import dask
import h5py


def load_image_data(camera="srf02-01"):
    """
    Loads and filters the image dataset from the 'output' directory.

    This version includes daytime and date filters but does NOT apply any
    sky-based masks, making it suitable for the hand-labeled dataset.

    Returns:
        xr.Dataset: The loaded and filtered dataset, computed into memory.
    """
    
    if camera == "COBALT":
        cams = ['3-7', '5-1', '5-3', '5-4']
        dss = [load_image_data(camera=cam) for cam in cams]
        # Keep which camera each image came from (needed e.g. for sun elevation)
        dss = [d.assign_coords(camera=("index", np.full(d.sizes["index"], cam))) for d, cam in zip(dss, cams)]
        return xr.concat(dss, dim="index")
        
    
    data_dir = RAW_DIR

    # Load all netCDF files
    ds = xr.open_mfdataset(
        str(data_dir / f"transients/{camera}/{camera}*.nc"),
        combine="nested",
        concat_dim="index",
    )
    # this is going to load the data with about 1 chunk per file (per day), leading to 365 chunks.
    # Total length of index is 78263 (for srf02-01).
    # Join together smaller chunks to have about 16 chunks total.
    # Join at the "seams" between days to avoid splitting days across chunks.
    n_chunks = 100
    chunk_size = int(np.ceil(len(ds.index) / n_chunks))
    day_starts = (
        np.where(np.diff(ds.time.dt.floor("D").values) != np.timedelta64(0, "D"))[0] + 1
    )
    new_chunks = []
    last_index = 0
    for day_start in day_starts:
        if day_start - last_index >= chunk_size:
            new_chunks.append((day_start - last_index).item())
            last_index = day_start
    if last_index < len(ds.index):
        new_chunks.append((len(ds.index) - last_index).item())
    ds = ds.chunk({"index": new_chunks})

    # n_failures exists as a data variable with no dimension in the underlying data.
    # when loaded, it gets broadcast onto the 'index' dimension.
    # we want to keep one value per underlying file, but it doesn't make sense to have it in the image dataset.
    # so we move it to an attribute.
    # group by ds.time.dt.floor("D") to get one value per day
    if "n_failures" in ds.data_vars:
        n_failures_per_day = (
            ds["n_failures"].groupby(ds.time.dt.floor("D")).first().compute()
        )
        ds.attrs["n_failures_per_day"] = n_failures_per_day.to_dict()
        ds = ds.drop_vars("n_failures")

    # Filter for daytime hours
    # day_mask = (ds.time.dt.hour < 18) & (ds.time.dt.hour > 7)
    # ds_day = ds.where(day_mask.compute(), drop=True)
    ds_day = ds

    # Filter for dates after the known "dirty" data period
    if camera == "3-7":
        ds_clean = ds_day.where(
            (ds_day.time > np.datetime64(dt.datetime(2025, 3, 7, 10, 20))).compute(),
            drop=True,
        )
        ds_clean = ds_clean.where(ds_clean.image.isel(color=0).notnull().any(['x','y']).compute(), drop=True)
    else:
        ds_clean = ds_day

    # Compute the dataset to load it into memory for faster processing
    # make x and y explicit coordinates.
    ds_clean["x"] = ds_clean.x.compute()
    ds_clean["y"] = ds_clean.y.compute()

    # ds_clean["image"] = ds_clean["image"].where(
        # ((ds_clean["image"] != 0) & ds_clean.image.notnull())
    # )
    return ds_clean


def get_number_of_images(camera="srf02-01", min_sun_elevation=None, window=None):
    """
    Returns the number of images in the dataset for a specific camera.

    A lightweight alternative to loading the entire dataset.

    Args:
        camera (str): The camera identifier.
        min_sun_elevation (float, optional): only count images taken with the
            sun at least this many degrees up (see transitrails.camera.daylight).
        window (tuple, optional): (start, end) UTC; count images with
            start <= time < end.

    Returns:
        int: The number of images in the dataset.
    """
    if camera == "COBALT":
        cams = ['3-7', '5-1', '5-3', '5-4']
        return sum(get_number_of_images(cam, min_sun_elevation, window) for cam in cams)

    if min_sun_elevation is not None or window is not None:
        from .daylight import image_times, is_daylight

        t = image_times(camera)
        keep = np.ones(len(t), bool)
        if window is not None:
            keep &= (t >= pd.Timestamp(window[0])) & (t < pd.Timestamp(window[1]))
        if camera == "3-7":  # as load_image_data: after the dirty-optics period
            keep &= t > pd.Timestamp(2025, 3, 7, 10, 20)
        if min_sun_elevation is not None:
            keep &= is_daylight(t, camera, min_sun_elevation)
        return int(keep.sum())

    data_dir = RAW_DIR

    # xr.open_mfdataset builds a full dask-backed Dataset across every file
    # and variable (including the multi-hundred-MB "image" arrays), which is
    # extremely slow just to count images. These files are HDF5 under the
    # hood, so read the "time" dataset's shape directly with h5py instead -
    # this only touches file headers, not any array data.
    files = sorted(data_dir.glob(f"transients/{camera}/{camera}*.nc"))
    n_images = 0
    for f in files:
        with h5py.File(f, "r") as ds:
            n_images += ds["time"].shape[0]
    return n_images


def index_trail(ds, icao, dtime):
    """
    Indexes the dataset for a specific ICAO code and date.

    Args:
        ds (xr.Dataset): The dataset to index.
        icao (str): The ICAO code to filter by.
        date (dt.datetime): The date to filter by.

    Returns:
        xr.Dataset: The indexed dataset.
    """
    ds_im = ds.where(
        (
            (ds.time.dt.year == dtime.year)
            & (ds.time.dt.month == dtime.month)
            & (ds.time.dt.day == dtime.day)
            & (ds.icao == icao)
        ).compute(),
        drop=True,
    )
    if ds_im.index.size == 0:
        raise ValueError(f"No data found for ICAO {icao} on date {dtime.date()}")
    if ds_im.index.size > 1:
        ds_im["time_err"] = np.abs(ds_im.time - np.datetime64(dtime))
        ds_im = ds_im.sortby("time_err")    
        print(
            f"Multiple images found for {icao} on {dtime.date()}; using the nearest one."
        )
    ds_im = ds_im.isel(index=0).squeeze()
    return ds_im
