"""Write the Zenodo deposit: the OUTPUT_DIR files the paper scripts read, without
flight positions and with pseudonymised aircraft identifiers.

    python jobs/make_deposit.py EXPORT_DIR [MAP_CSV]

The flight data are recorded from adsb.fi, whose open-data terms don't allow
licensing the data, so the deposit leaves out aircraft positions (lat, lon,
alt_baro, alt_geom) and the Mode-S state (camera_with_winds.pq). Pressure at the
aircraft, time, camera, ERA5 values, lifetimes, detections and labels are kept.
ICAO addresses are replaced by random IDs, the same in every file, so the files
still join on (icao, time). The ICAO -> ID table is written to MAP_CSV (default:
<EXPORT_DIR>_PRIVATE_icao_map.csv, beside the export, not in it) and reused on
reruns so the IDs stay stable; keep it private. Derived ceilometer data (the
vis_range / is_vis columns) are left out too; the cloud stratum of each sampled
frame stays in the "bin" column.

OUTPUT_DIR is only read. The ceilometer caches, the sample image files and the
Mode-S winds are not exported.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from transitrails.paths import OUTPUT_DIR

COBALT_CAMS = ["3-7", "5-1", "5-3", "5-4"]
PARQUET = (
    [f"measured_detections_cobalt_{c}_xarray.pq" for c in COBALT_CAMS]
    + ["measured_detections_sirta_xarray.pq"]
    + [f"detection_meteorology_cobalt_{c}_xarray.pq" for c in COBALT_CAMS]
    + ["detection_meteorology_sirta_xarray.pq"]
    + ["counterfactual_meteorology_cobalt.pq", "counterfactual_meteorology_sirta.pq"]
    + ["labelled_sample_cobalt.pq", "labelled_sample_sirta.pq"]
)
COPY = [
    "observable_lifetime_grid_tau0.10_b1.1_tm0.01.npz",
]
README = Path(__file__).with_name("deposit_README.md")  # written to the export as README.md
DETECTIONS = sorted(p.name for p in OUTPUT_DIR.glob("detections_*.nc"))
DROP = ["lat", "lon", "alt_baro", "alt_geom", "vis_range", "is_vis"]


def load_map(path, icaos):
    """ICAO -> random ID ("p" + 5 hex digits), extending an existing table."""
    m = pd.read_csv(path, dtype=str).set_index("icao")["id"].to_dict() if path.exists() else {}
    new = sorted(set(icaos) - set(m))
    if new:
        used = {int(v[1:], 16) for v in m.values()}
        free = np.setdiff1d(np.arange(16**5), list(used))
        picks = np.random.default_rng().choice(free, size=len(new), replace=False)
        m.update({icao: f"p{k:05x}" for icao, k in zip(new, picks)})
        pd.DataFrame({"icao": list(m), "id": list(m.values())}).to_csv(path, index=False)
    return m


def main(export, map_csv):
    export.mkdir(parents=True, exist_ok=True)
    tables = {f: pd.read_parquet(OUTPUT_DIR / f) for f in PARQUET}
    icaos = set().union(*(set(t["icao"].astype(str)) for t in tables.values() if "icao" in t))
    for f in DETECTIONS:
        with xr.open_dataset(OUTPUT_DIR / f) as ds:
            icaos |= set(ds["icao"].values.astype(str))
    ids = load_map(map_csv, icaos)

    for f, t in tables.items():
        t = t.drop(columns=[c for c in DROP if c in t])
        if "icao" in t:
            t["icao"] = t["icao"].astype(str).map(ids)
        t.to_parquet(export / f)
    for f in DETECTIONS:
        with xr.open_dataset(OUTPUT_DIR / f) as ds:
            ds = ds.load()
        ds["icao"] = ("index", np.array([ids[i] for i in ds["icao"].values.astype(str)]))
        ds.to_netcdf(export / f)
    for f in COPY:
        shutil.copy2(OUTPUT_DIR / f, export / f)
    shutil.copy2(README, export / "README.md")
    print(f"wrote {len(tables) + len(DETECTIONS) + len(COPY) + 1} files to {export}; "
          f"{len(ids)} aircraft IDs in {map_csv}")


if __name__ == "__main__":
    export = Path(sys.argv[1])
    map_csv = Path(sys.argv[2]) if len(sys.argv) > 2 else export.parent / f"{export.name}_PRIVATE_icao_map.csv"
    if export.resolve() == OUTPUT_DIR.resolve():
        sys.exit("EXPORT_DIR must not be OUTPUT_DIR")
    main(export, map_csv)
