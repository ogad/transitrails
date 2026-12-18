# %%
"""Top-up of the SIRTA stratified sample (2026-11-25).

The SIRTA sample's 115-frame shortfall (the not-SAC detection bins hold only
34 and 51 flights) was allocated to the cloudy just-below-SAC no-detection
bin. This draws 115 more frames from the bin that most limits the headline
comparison: cloud-free, well below the SAC (T < T_SAC - 5 K), no detection.

Same definitions as jobs/stratified_sample.py: pressure-dependent SAC
(eta = 0.3), "NotVis" = no cloud base in the hour (ceilometer.sirta_vertical_visibility),
detections matched to the second. Drawn only from daylight flights in the
analysis window, and excluding flights already in the sample. Within the bin
the union with the original frames is still a simple random sample of the
bin's daylight population.

    python jobs/stratified_topup.py
writes jobs/output/stratified_sample_sirta_topup.pq
"""
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from transitrails.sac import t_crit_sac_as_sampled
from transitrails import ceilometer
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.daylight import in_analysis

N_TOPUP = 115
BIN = "NotVis_VerySAC_NoDet"
SEED = 20261125
out = OUTPUT_DIR


def delta_t_sac(d):
    rhi = d.pressure * d.q / (0.622 + 0.378 * d.q) * 100 / p_i_0_murphy_koop(d.t)
    # The threshold these strata were drawn on: RHi passed to pycontrails as if
    # it were liquid RH, 0.5-3 K too warm (transitrails.sac). Kept so the script
    # reproduces the drawn sample; analysis cells use transitrails.sac.t_crit_sac.
    return d.t - t_crit_sac_as_sampled(d.t, rhi, d.pressure * 100, eta=0.3)


det = pd.read_parquet(out / "measured_detections_sirta_xarray.pq")
cf = pd.read_parquet(out / "counterfactual_meteorology_sirta.pq")  # time column "date"
vis = ceilometer.sirta_vertical_visibility().to_dataset()

cf = cf[in_analysis(cf.date, cf.camera)].copy()
key = lambda icao, t: icao.str.cat(t.dt.strftime("%Y-%m-%dT%H%M%S"))
cf["is_det"] = key(cf.icao, cf.date).isin(key(det.icao, det.time))
cf["vis_range"] = vis.vertical_visibility.sel(time=cf.date.dt.round("h").values).values
cf["delta_t_sac"] = delta_t_sac(cf)

pool = cf[cf.vis_range.isna() & (cf.delta_t_sac < -5) & ~cf.is_det]
sampled = pd.read_parquet(out / "stratified_sample_sirta.pq")
pool = pool[~key(pool.icao, pool.date).isin(key(sampled.icao, sampled.time))]
print(f"{BIN}: {len(pool)} daylight flights not yet sampled")

top = pool.sample(n=N_TOPUP, random_state=SEED).copy()
top["bin"] = BIN
top["time"] = top["date"]
top["topup"] = True
top.to_parquet(out / "stratified_sample_sirta_topup.pq", index=True)
print(f"wrote {len(top)} rows -> stratified_sample_sirta_topup.pq")

# %%
