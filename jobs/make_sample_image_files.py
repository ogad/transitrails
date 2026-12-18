# %%
from transitrails.paths import OUTPUT_DIR
import pandas as pd
from transitrails.camera import load_image_data
import numpy as np
import sys
from transitrails.sample_index import sample_index


campaign = sys.argv[1] if len(sys.argv) > 1 else "COBALT"
# Optional suffix, e.g. "topup": stratified_sample_sirta_topup.pq -> sample_sirta_topup.nc
suffix = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
print(f"Loading {campaign} dataset and sample dataframe...")
ds_ims = load_image_data('srf02-01' if campaign == 'SIRTA' else campaign) # big lazy loaded dataset of images
df_sample = pd.read_parquet(OUTPUT_DIR / f"stratified_sample_{campaign.lower()}{suffix}.pq")


dim = "index"       # the 90k-long dimension

print("Loading keys...")
# 1. Pull the two key variables into memory. This is the only read you can't avoid.
keys = ds_ims[["time", "icao"]].load()

print("Normalising keys...")
# To the second: at minute resolution the same aircraft seen by another camera
# (or twice) in that minute was pulled in too (1260 images for 1200 samples).
ds_keys = keys.time.dt.strftime("%Y-%m-%dT%H%M%S").str.cat(keys.icao)

# 2. Normalise the dataframe side identically
want = df_sample.time.dt.strftime("%Y-%m-%dT%H%M%S").str.cat(df_sample.icao)

print("Performing hash join...")
# 3. Hash join. Milliseconds for 90k rows.
pos = np.flatnonzero(ds_keys.isin(want))
# Keep one image per sampled flight.
_, first = np.unique(ds_keys.values[pos], return_index=True)
pos = np.sort(pos[first])
print(f"matched {len(pos)} / {ds_keys.size} rows for {want.nunique()} sampled flights")

print("Extracting subset...")
# 4. One positional index. flatnonzero is already sorted, which matters a lot.
sub = ds_ims.isel({dim: pos})

print("Saving subset to netCDF...")
del sub.attrs['n_failures_per_day']
out = OUTPUT_DIR / f"sample_{campaign.lower()}{suffix}.nc"
sub.to_netcdf(out)
sample_index(out)  # frame index (icao, time) for the analysis, without the images

# %%
