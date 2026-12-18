# %%
"""Redraw the SIRTA stratified sample on the cloud-base definition (2026-11-25).

The earlier SIRTA samples were stratified on the CHM15k vertical visibility,
which is empty under most mid- and high-level cloud, so their "cloud-free"
strata did not match Table 2 / Fig. 3. This redraws SIRTA with the same design
as COBALT, on the cloud definition of transitrails.ceilometer:

  * 12 cells: cloud (cloud base, hourly minimum) x SAC status (G(p), eta 0.3,
    5 K) x algorithm outcome (Det / NoDet), daylight and analysis window only;
  * 100 frames per cell (all of a cell's flights if fewer);
  * the shortfall goes to the cloud-free, well-below-SAC, no-detection cell,
    the cell that limits the best-bin comparison between the sites.

Frames already hand-labelled (Run2 and its top-up) keep their labels; the
labeller was blind to strata, so a label belongs to the image. Only frames
never labelled need labelling.

    python jobs/stratified_resample_sirta.py
writes
    jobs/output/stratified_sample_sirta.pq          the full new design (1200 rows)
    jobs/output/stratified_sample_sirta_cbhnew.pq   the frames still to label
The previous sample is archived as archive/stratified_sample_sirta_vv.pq.
"""
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import numpy as np
import pandas as pd
from transitrails.sac import t_crit_sac_as_sampled
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.daylight import in_analysis
from transitrails import ceilometer
from transitrails.sample_index import sample_index

O = OUTPUT_DIR
TARGET = 100
TOPUP_CELL = "NotVis_VerySAC_NoDet"  # "NotVis" = no cloud base (sampler naming)
SEED = 42


def sac_class(d, deg_below=-5.0):
    rhi = d.pressure * d.q / (0.622 + 0.378 * d.q) * 100 / p_i_0_murphy_koop(d.t)
    # The threshold these strata were drawn on: RHi passed to pycontrails as if
    # it were liquid RH, 0.5-3 K too warm (transitrails.sac). Kept so the script
    # reproduces the drawn sample; analysis cells use transitrails.sac.t_crit_sac.
    dt = d.t - t_crit_sac_as_sampled(d.t, rhi, d.pressure * 100)
    return np.where(dt.between(deg_below, 0), "JustSAC", np.where(dt < deg_below, "VerySAC", "NotSAC"))


key = lambda d: d.icao + d.time.dt.strftime("%Y-%m-%dT%H%M%S")

det = pd.read_parquet(O / "measured_detections_sirta_xarray.pq").merge(
    pd.read_parquet(O / "detection_meteorology_sirta_xarray.pq"),
    on=["icao", "time"], how="left", suffixes=("", "_m"))
det = det[in_analysis(det.time, "srf02-01")].reset_index(drop=True)
cf = pd.read_parquet(O / "counterfactual_meteorology_sirta.pq").rename(columns={"date": "time"})
cf = cf[in_analysis(cf.time, cf.camera)].reset_index(drop=True)
cf = cf[~key(cf).isin(key(det))].reset_index(drop=True)

cbh = ceilometer.sirta_cloud_base()
for d, kind in [(det, "Det"), (cf, "NoDet")]:
    cloud = np.where(ceilometer.is_cloudy("sirta", d.time, cbh), "Vis", "NotVis")
    d["bin"] = pd.Series(cloud) + "_" + sac_class(d) + "_" + kind
pools = {c: g for c, g in pd.concat([det, cf]).groupby("bin")}

draws, short = [], 0
for c, g in sorted(pools.items()):
    if c == TOPUP_CELL:
        continue
    k = min(TARGET, len(g))
    short += TARGET - k
    draws.append(g.sample(n=k, random_state=SEED))
draws.append(pools[TOPUP_CELL].sample(n=TARGET + short, random_state=SEED))
new = pd.concat(draws, ignore_index=True)
new["camera"] = "srf02-01"

# Already-labelled frames: Run2 (sample_sirta.nc) and its top-up (sample_sirta_topup.nc)
labelled = set()
for nc, csv in [(O / "sample_sirta.nc", O / "sample_labels_Run2.csv"),
                (O / "sample_sirta_topup.nc", O / "sample_labels_Run2_topup.csv")]:
    idx = sample_index(nc)
    lab = pd.read_csv(csv).drop_duplicates("png", keep="last")
    m = lab.png.str.extract(rf"^{nc.stem}_(\d+)\.png$")[0].dropna().astype(int).to_numpy()
    labelled |= set(pd.Series(idx.icao.values[m]) + pd.Series(pd.to_datetime(idx.time.values[m])).dt.strftime("%Y-%m-%dT%H%M%S"))
new["already_labelled"] = key(new).isin(labelled)

print(new.groupby("bin").agg(n=("already_labelled", "size"), already=("already_labelled", "sum")).to_string())
print(f"total {len(new)} | already labelled {int(new.already_labelled.sum())} | to label {int((~new.already_labelled).sum())}")

new.to_parquet(O / "stratified_sample_sirta.pq", index=False)
new[~new.already_labelled].to_parquet(O / "stratified_sample_sirta_cbhnew.pq", index=False)

# %%
