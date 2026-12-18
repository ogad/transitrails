# %%
from transitrails.paths import OUTPUT_DIR
import pandas as pd

cam = '5-4'
campaign = 'COBALT'

df = pd.read_parquet(OUTPUT_DIR / f"detection_q_{campaign.lower()}_{cam}_xarray.pq")

df_t = pd.read_parquet(OUTPUT_DIR / f"detection_t_{campaign.lower()}_{cam}_xarray.pq")

df = df.merge(
    df_t[['icao', 'time', 't']],
    on=["icao", "time"],
    suffixes=("", "_t"),
)

df.to_parquet(OUTPUT_DIR / f"detection_meteorology_{campaign.lower()}_{cam}_xarray.pq")
# %%
