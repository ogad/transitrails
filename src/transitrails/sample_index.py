"""Frame index of the stratified-sample image files.

jobs/make_sample_image_files.py writes the sampled images to
OUTPUT_DIR/sample_<site>[_<suffix>].nc, and the labeller shows them as PNGs
named <nc stem>_NNNNN.png, NNNNN being the frame's position in that file. So the
labels map to flights through the frame order alone. The index keeps that order
(icao and time per frame) without the images, which are not distributed:
sample_index reads <nc stem>_index.pq when it exists and otherwise builds it
from the .nc and saves it alongside.
"""
from pathlib import Path

import pandas as pd
import xarray as xr


def index_path(nc):
    """Where the index of a sample file lives: <nc stem>_index.pq beside it."""
    nc = Path(nc)
    return nc.with_name(f"{nc.stem}_index.pq")


def sample_index(nc):
    """DataFrame (icao, time) with one row per frame of the sample file, in frame order."""
    path = index_path(nc)
    if path.exists():
        return pd.read_parquet(path)
    with xr.open_dataset(nc) as ds:
        idx = pd.DataFrame({
            "icao": ds["icao"].values.astype(str),
            "time": pd.to_datetime(ds["time"].values),
        })
    idx.to_parquet(path, index=False)
    return idx
