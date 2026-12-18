# %%
"""Top up the COBALT stratified sample to 100 daylight frames per cell (2026-11-26).

The COBALT sample (2026-11-24) was drawn before the daylight criterion existed,
so 87 of its frames (sun < 3 deg) are excluded from the analysis, leaving some
cells short of 100. Within each cell the remaining daylight frames are a random
sample of the cell's daylight flights; adding a random draw from the cell's
other daylight flights therefore gives a random sample of exactly 100 -- the
same design as SIRTA (jobs/stratified_resample_sirta.py).

Cells use the analysis definitions: cloud from transitrails.ceilometer
(LIDARNET cloud base; identical to the sampler's for COBALT), SAC with G(p),
eta 0.3, 5 K; daylight and analysis window only.

    python jobs/stratified_topup_cobalt.py
writes
    jobs/output/stratified_sample_cobalt.pq        the design: 1200 daylight frames
    jobs/output/stratified_sample_cobalt_topup.pq  the new frames, to label
The 2026-11-24 sample is archived as archive/stratified_sample_cobalt_run2.pq.
"""
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import numpy as np
import pandas as pd
from transitrails.sac import t_crit_sac_as_sampled
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.daylight import in_analysis, image_index
from transitrails import ceilometer

O = OUTPUT_DIR
CAMS = ["3-7", "5-1", "5-3", "5-4"]
TARGET = 100
SEED = 20261126


def sac_class(d, deg_below=-5.0):
    rhi = d.pressure * d.q / (0.622 + 0.378 * d.q) * 100 / p_i_0_murphy_koop(d.t)
    # The threshold these strata were drawn on: RHi passed to pycontrails as if
    # it were liquid RH, 0.5-3 K too warm (transitrails.sac). Kept so the script
    # reproduces the drawn sample; analysis cells use transitrails.sac.t_crit_sac.
    dt = d.t - t_crit_sac_as_sampled(d.t, rhi, d.pressure * 100)
    return np.where(dt.between(deg_below, 0), "JustSAC", np.where(dt < deg_below, "VerySAC", "NotSAC"))


key = lambda d: d.icao + d.time.dt.strftime("%Y-%m-%dT%H%M%S")
cbh = ceilometer.lidarnet_cloud_base()

# Daylight populations per cell
dets = []
for cam in CAMS:
    d = pd.read_parquet(O / f"measured_detections_cobalt_{cam}_xarray.pq").merge(
        pd.read_parquet(O / f"detection_meteorology_cobalt_{cam}_xarray.pq"),
        on=["icao", "time"], how="left", suffixes=("", "_m"))
    dets.append(d.assign(camera=cam))
det = pd.concat(dets, ignore_index=True)
det = det[in_analysis(det.time, det.camera)].reset_index(drop=True)
cf = pd.read_parquet(O / "counterfactual_meteorology_cobalt.pq")
cf = cf[in_analysis(cf.time, cf.camera)].reset_index(drop=True)
cf = cf[~key(cf).isin(key(det))].reset_index(drop=True)
for d, kind in [(det, "Det"), (cf, "NoDet")]:
    cloud = np.where(ceilometer.is_cloudy("cobalt", d.time, cbh), "Vis", "NotVis")
    d["bin"] = pd.Series(cloud) + "_" + sac_class(d) + "_" + kind
pools = {c: g for c, g in pd.concat([det, cf]).groupby("bin")}

# Existing sample, daylight frames only
old = pd.read_parquet(O / "stratified_sample_cobalt.pq")
ix = image_index(CAMS).drop_duplicates(["icao", "time"])
old = old.drop(columns=["camera"], errors="ignore").merge(ix, on=["icao", "time"], how="left")
old["camera"] = old["camera"].fillna("5-1")  # a handful of ambiguous pairs; as the analysis
day = old[in_analysis(old.time, old.camera)].copy()
day["bin_check"] = (np.where(ceilometer.is_cloudy("cobalt", day.time, cbh), "Vis", "NotVis")
                    + "_" + sac_class(day) + "_" + day.bin.str.split("_").str[2])
assert (day.bin_check == day.bin).all(), "sampled bins disagree with the analysis definitions"
print(f"existing sample: {len(old)} frames, {len(day)} in daylight")

topups = []
for c, g in sorted(pools.items()):
    have = (day.bin == c).sum()
    need = TARGET - have
    if need <= 0:
        continue
    avail = g[~key(g).isin(key(old))]
    topups.append(avail.sample(n=need, random_state=SEED).assign(bin=c))
    print(f"{c:22s} daylight {have:3d} -> +{need} (from {len(avail)} available)")
top = pd.concat(topups, ignore_index=True)
print(f"top-up: {len(top)} frames")

design = pd.concat([day.drop(columns=["bin_check"]), top], ignore_index=True)
assert design.groupby("bin").size().eq(TARGET).all() and len(design) == 12 * TARGET
design.to_parquet(O / "stratified_sample_cobalt.pq", index=False)
top.to_parquet(O / "stratified_sample_cobalt_topup.pq", index=False)
print("wrote stratified_sample_cobalt.pq (1200 daylight frames) and stratified_sample_cobalt_topup.pq")

# %%
