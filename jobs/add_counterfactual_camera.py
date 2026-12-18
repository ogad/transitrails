# %%
"""Add a `camera` column to the counterfactual files, matching each sampled
flight to the image it was drawn from (exact icao and time).

    python jobs/add_counterfactual_camera.py

Needed for per-camera quantities such as sun elevation. New counterfactual
samples from generate_counterfactual_met_data_template.py carry the camera
already; this back-fills the existing files. Rows matching images from more
than one camera (same aircraft, same second) take the first camera in
alphabetical order; the cameras sit within ~40 km, so for sun elevation the
choice is immaterial.
"""
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import pandas as pd
from transitrails.camera.daylight import image_index

outdir = OUTPUT_DIR
SITES = {"cobalt": ["3-7", "5-1", "5-3", "5-4"], "sirta": ["srf02-01"]}

for site, cams in SITES.items():
    ix = image_index(cams).sort_values("camera").drop_duplicates(["icao", "time"], keep="first")
    for kind, tcol in [("positions", "date"), ("meteorology", "time")]:
        f = outdir / f"counterfactual_{kind}_{site}.pq"
        df = pd.read_parquet(f)
        t = "date" if "date" in df.columns else tcol
        df = df.drop(columns=["camera"], errors="ignore")
        out = df.merge(ix.rename(columns={"time": t}), on=["icao", t], how="left")
        if len(out) != len(df) or out.camera.isna().any():
            raise ValueError(f"{f.name}: {out.camera.isna().sum()} rows without a camera")
        out.to_parquet(f)
        print(f"{f.name}: camera added; per camera {out.camera.value_counts().sort_index().to_dict()}")

# %%
