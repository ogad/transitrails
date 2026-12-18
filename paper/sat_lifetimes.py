"""Sentinel-2/Landsat-IAGOS collocations with the Sentinel-2 lifetime chosen.

SAT_CSV is the public collocation table of Woldhuis et al. (2026),
doi:10.4121/a1e4d5b4-5af2-4a13-8152-a1e8d49c297f.v1 (code release). It has no lifetimes; those
come from LIFETIMES_CSV, kept in this repo (paper/data/sentinel2_lifetimes.csv),
joined on (scene_id, icao24).

`lifetime_length_speed` is annotation length / aircraft ground speed. That
length stops 300 m short of the annotated polygon and ignores the wind.
`lifetime_dry_advection` is the contrail age from a pycontrails DryAdvection
run of the IAGOS trajectory, matched to the oldest annotated point. Across the
annotated cases it equals the full polygon extent / (ground speed - along-track
wind) (r = 0.999, median -0.1 s), so it treats wind advection as the camera
ages do. It is ~1 s longer than the length/speed lifetime (median; IQR +0.1
to +2.3 s).

SAT_LIFETIME selects which one appears as `lifetime`; both are kept. Rows
without an annotation (and all Landsat rows) have no lifetime in either.

Under "dry_advection" the 12 annotations shorter than 300 m, whose
length/speed lifetime is 0 and which `lifetime > 0` filters therefore dropped,
get lifetimes of 1.2-3.9 s and enter the sample. Pass keep_zero_length=False
to keep the old sample.
"""
from transitrails.paths import RAW_DIR
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SAT_CSV = RAW_DIR / "woldhuis2026" / "landsat_sentinel_collocations_20260216.csv"
LIFETIMES_CSV = HERE / "data" / "sentinel2_lifetimes.csv"

# "dry_advection" or "length_speed"; the environment variable lets a script
# be rerun with the old definition for comparison.
SAT_LIFETIME = os.environ.get("SAT_LIFETIME", "dry_advection")


def read_commented_csv(csv):
    """A CSV whose leading lines are '#' comments. (Not comment="#": that
    would also cut any field containing '#'.)"""
    with open(csv) as f:
        n = 0
        while f.readline().startswith("#"):
            n += 1
    return pd.read_csv(csv, skiprows=n)


def load_collocations(csv=SAT_CSV, lifetime=SAT_LIFETIME, keep_zero_length=True):
    df = read_commented_csv(csv)
    df = df.merge(read_commented_csv(LIFETIMES_CSV), on=["scene_id", "icao24"],
                  how="left", validate="one_to_one")
    if lifetime == "dry_advection":
        df["lifetime"] = df.lifetime_dry_advection
        if not keep_zero_length:
            df.loc[df.lifetime_length_speed == 0, "lifetime"] = 0.0
    elif lifetime == "length_speed":
        df["lifetime"] = df.lifetime_length_speed
    else:
        raise ValueError(f"unknown lifetime {lifetime!r}")
    return df
