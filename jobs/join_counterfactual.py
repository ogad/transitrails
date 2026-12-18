# %%
"""Join the per-variable ERA5 files from JASMIN into one meteorology file.

    python jobs/join_counterfactual.py [cobalt|sirta]

Reads output/counterfactual_{q,t,u,v}_{site}_xarray.pq and writes
output/counterfactual_meteorology_{site}.pq: q's columns plus t, u and v.
"""
from transitrails.paths import OUTPUT_DIR
import sys
from pathlib import Path
import pandas as pd

site = sys.argv[1] if len(sys.argv) > 1 else "cobalt"
outdir = OUTPUT_DIR
key = ["icao", "time"]

df = pd.read_parquet(outdir / f"counterfactual_q_{site}_xarray.pq")
for v in ["t", "u", "v"]:
    dv = pd.read_parquet(outdir / f"counterfactual_{v}_{site}_xarray.pq")
    df = df.merge(dv[key + [v]], on=key, how="left", validate="one_to_one")

positions = pd.read_parquet(outdir / f"counterfactual_positions_{site}.pq")
if len(df) != len(positions):
    raise ValueError(f"{len(df)} rows after the join vs {len(positions)} positions")
if not df.set_index(key).index.equals(
    positions.rename(columns={"date": "time"}).set_index(key).index
):
    raise ValueError("ERA5 files don't match the current positions file")

print(f"{len(df)} rows, {df.time.min()} to {df.time.max()}")
print("NaN per variable:", df[["q", "t", "u", "v"]].isna().sum().to_dict())
df.to_parquet(outdir / f"counterfactual_meteorology_{site}.pq")

# %%
