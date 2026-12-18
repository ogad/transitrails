# %%
from transitrails.paths import OUTPUT_DIR, RAW_DIR, TABLES_DIR
from transitrails.record import Tee
from transitrails import ceilometer
import xarray as xr
from pathlib import Path
import pandas as pd
import numpy as np

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.sac import t_crit_sac
from transitrails.camera.daylight import in_analysis
from transitrails.day_bootstrap import DayBootstrap
import matplotlib.pyplot as plt


def _with_camera(ds):
    """open_mfdataset preprocess: tag each detection attempt with its camera,
    taken from the file name (detections_<site>_<camera>_YYYY_MM.nc)."""
    name = Path(ds.encoding["source"]).name
    parts = name.split("_")
    cam = "srf02-01" if parts[1] == "sirta" else parts[2]
    return ds.drop_vars("index").assign(camera=("index", np.full(ds.sizes["index"], cam)))


def _daylight_attempts(ds):
    """Keep detection attempts made in daylight (see transitrails.camera.daylight)."""
    keep = in_analysis(ds.time.values, ds.camera.values)
    return ds.isel(index=np.flatnonzero(keep))


# SIRTA vertical visibility, hourly minimum (built from the raw CHM15k files)
vis = ceilometer.sirta_vertical_visibility().to_dataset()


def load_cobalt_vis():
    dfs = Path(RAW_DIR / "lidarnet_low_cloud/boscombe-down/").glob(
        "*.pq"
    )
    df_vis = pd.concat([pd.read_parquet(f) for f in dfs], ignore_index=True)
    df_vis = df_vis.sort_values("time").reset_index(drop=True)
    df_vis["lowest_cloud_km"] *= 1000
    df_vis = df_vis.rename(columns={"lowest_cloud_km": "vertical_visibility"})
    df_vis["vertical_visibility"] = df_vis["vertical_visibility"].where(
        df_vis["qc_flag"] == 0, np.nan
    )
    df_vis["ceilometer_mask"] = df_vis["qc_flag"] == 0
    vis_cobalt = xr.Dataset(
        {
            "vertical_visibility": (("time"), df_vis["vertical_visibility"].values),
            "ceilometer_mask": (
                ("time"),
                df_vis["ceilometer_mask"].values.astype(bool),
            ),
        },
        coords={"time": pd.to_datetime(df_vis["time"].values)},
    )
    return vis_cobalt


vis_cobalt = load_cobalt_vis()

dict_vis = {"sirta": vis, "cobalt": vis_cobalt}


# %%
ds_dets = xr.open_mfdataset(
    str(OUTPUT_DIR / "detections_sirta_*.nc"),
    preprocess=_with_camera,
    combine="nested",
    concat_dim="index",
)
ds_dets = _daylight_attempts(ds_dets)
ds_dets["flag_rejected"] = ds_dets.flag_rejected.load()

outdir =OUTPUT_DIR

df = pd.read_parquet(
    OUTPUT_DIR
    / "measured_detections_sirta_xarray.pq"
)
df_met = pd.read_parquet(
    OUTPUT_DIR
    / "detection_meteorology_sirta_xarray.pq"
)
df = df.merge(df_met, on=["icao", "time"], how="left", suffixes=("", "_met"))

df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
df["p_i_sat"] = p_i_0_murphy_koop(df.t)
df["rhi"] = df.p_wv / df.p_i_sat

df_counter = pd.read_parquet(outdir / "counterfactual_meteorology_sirta.pq")

df_counter["p_wv"] = (
    df_counter.pressure * df_counter.q / (0.622 + (1 - 0.622) * df_counter.q) * 100
)
df_counter["p_i_sat"] = p_i_0_murphy_koop(df_counter.t)
df_counter["rhi"] = df_counter.p_wv / df_counter.p_i_sat

# Daylight only, as for the detection attempts
df = df[in_analysis(df.time, "srf02-01")].copy()
df_counter = df_counter[in_analysis(df_counter.date, df_counter.camera)].copy()  # time column is "date" here

# SAC threshold (transitrails.sac: RHi converted to liquid RH); low/high
# are the engine efficiency bounds 0.4/0.2
for d in (df, df_counter):
    for col, eta in (("t_crit_central", 0.3), ("t_crit_low", 0.4), ("t_crit_high", 0.2)):
        d[col] = t_crit_sac(d.t, d.rhi, d.pressure * 100, eta=eta)


df["delta_t_sac"] = df.t - df.t_crit_central
df["delta_t_sac_high"] = df.t - df.t_crit_high
df["delta_t_sac_low"] = df.t - df.t_crit_low

df_counter["delta_t_sac"] = df_counter.t - df_counter.t_crit_central
df_counter["delta_t_sac_high"] = df_counter.t - df_counter.t_crit_high
df_counter["delta_t_sac_low"] = df_counter.t - df_counter.t_crit_low


scale_factor = ds_dets.sizes["index"] / len(df_counter)


df_counter = df_counter.rename(columns={"date": "time"})


# %%

ds_dets_cobalt = xr.open_mfdataset(
    str(OUTPUT_DIR / "detections_cobalt_*.nc"),
    preprocess=_with_camera,
    combine="nested",
    concat_dim="index",
)
ds_dets_cobalt = _daylight_attempts(ds_dets_cobalt)
ds_dets_cobalt["flag_rejected"] = ds_dets_cobalt.flag_rejected.load()

dfs_cobalt = []
for cam in ["3-7", "5-1", "5-3", "5-4"]:
    df_cobalt = pd.read_parquet(
        OUTPUT_DIR
        / f"measured_detections_cobalt_{cam}_xarray.pq"
    )
    df_cobalt["camera"] = cam

    df_met_cobalt = pd.read_parquet(
        OUTPUT_DIR
        / f"detection_meteorology_cobalt_{cam}_xarray.pq"
    )
    df_cobalt = df_cobalt.merge(
        df_met_cobalt, on=["icao", "time"], how="left", suffixes=("", "_met")
    )

    df_cobalt["p_wv"] = (
        df_cobalt.pressure * df_cobalt.q / (0.622 + (1 - 0.622) * df_cobalt.q) * 100
    )
    df_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_cobalt.t)
    df_cobalt["rhi"] = df_cobalt.p_wv / df_cobalt.p_i_sat

    dfs_cobalt.append(df_cobalt)

df_cobalt = pd.concat(dfs_cobalt, ignore_index=True)

df_counter_cobalt = pd.read_parquet(outdir / "counterfactual_meteorology_cobalt.pq")

df_counter_cobalt["p_wv"] = (
    df_counter_cobalt.pressure
    * df_counter_cobalt.q
    / (0.622 + (1 - 0.622) * df_counter_cobalt.q)
    * 100
)
df_counter_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_counter_cobalt.t)
df_counter_cobalt["rhi"] = df_counter_cobalt.p_wv / df_counter_cobalt.p_i_sat

# Daylight only, as for the detection attempts
df_cobalt = df_cobalt[in_analysis(df_cobalt.time, df_cobalt.camera)].copy()
df_counter_cobalt = df_counter_cobalt[
    in_analysis(df_counter_cobalt.time, df_counter_cobalt.camera)
].copy()

# SAC threshold (transitrails.sac: RHi converted to liquid RH); low/high
# are the engine efficiency bounds 0.4/0.2
for d in (df_cobalt, df_counter_cobalt):
    for col, eta in (("t_crit_central", 0.3), ("t_crit_low", 0.4), ("t_crit_high", 0.2)):
        d[col] = t_crit_sac(d.t, d.rhi, d.pressure * 100, eta=eta)


df_cobalt["delta_t_sac"] = df_cobalt.t - df_cobalt.t_crit_central
df_cobalt["delta_t_sac_high"] = df_cobalt.t - df_cobalt.t_crit_high
df_cobalt["delta_t_sac_low"] = df_cobalt.t - df_cobalt.t_crit_low

df_counter_cobalt["delta_t_sac"] = (
    df_counter_cobalt.t - df_counter_cobalt.t_crit_central
)
df_counter_cobalt["delta_t_sac_high"] = (
    df_counter_cobalt.t - df_counter_cobalt.t_crit_high
)
df_counter_cobalt["delta_t_sac_low"] = (
    df_counter_cobalt.t - df_counter_cobalt.t_crit_low
)

scale_factor_cobalt = ds_dets_cobalt.sizes["index"] / len(df_counter_cobalt)


# %%

import numpy as np


class _SiteBoot:
    """Day-block bootstrap for one site (transitrails.day_bootstrap): detection
    attempts, detections and counterfactual flights are all summed over the
    same resampled days, so each rate's numerator and denominator move together."""

    def __init__(self, ds_att, df_det, df_cf):
        self.att_t = pd.to_datetime(ds_att.time.values)
        self.att_det = (~ds_att.flag_rejected.values.astype(bool)).astype(float)
        self.det_t, self.cf_t = df_det.time, df_cf.time
        self.bs = DayBootstrap(self.att_t, self.det_t, self.cf_t)
        self.n_att = self.bs.total(self.att_t)
        self.n_det = self.bs.total(self.det_t)
        self.n_cf = self.bs.total(self.cf_t)

    def overall(self):
        """Detections / attempts."""
        return self.bs.ci(self.bs.total(self.att_t, self.att_det) / self.n_att)

    def rate(self, det_mask, cf_mask):
        """Detections in a subset / flights in that subset (counterfactual share x attempts)."""
        num = self.bs.total(self.det_t, np.asarray(det_mask, float))
        cf_sub = self.bs.total(self.cf_t, np.asarray(cf_mask, float))
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.bs.ci(num / (cf_sub / self.n_cf * self.n_att))

    def frac_cf(self, cf_mask):
        """Share of (counterfactual) flights in a subset."""
        return self.bs.ci(self.bs.total(self.cf_t, np.asarray(cf_mask, float)) / self.n_cf)

    def frac_det(self, det_mask):
        """Share of detections in a subset."""
        return self.bs.ci(self.bs.total(self.det_t, np.asarray(det_mask, float)) / self.n_det)

    def cond_cf(self, cf_mask, given_mask):
        """Share of (counterfactual) flights in `given_mask` that are also in `cf_mask`,
        as a ratio of day-resampled totals."""
        given = np.asarray(given_mask, bool)
        num = self.bs.total(self.cf_t, (np.asarray(cf_mask, bool) & given).astype(float))
        den = self.bs.total(self.cf_t, given.astype(float))
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.bs.ci(num / den)


_SITE_BOOTS = {}


def _site_boot(ds_att, df_det, df_cf):
    """One _SiteBoot per site, built on first use."""
    key = id(ds_att)
    if key not in _SITE_BOOTS:
        _SITE_BOOTS[key] = _SiteBoot(ds_att, df_det, df_cf)
    return _SITE_BOOTS[key]


def _vis_range(times, vis):
    """Ceilometer value for the hour nearest each time (vectorised lookup)."""
    return pd.Series(
        vis.vertical_visibility.sel(time=times.dt.round("h").values).values,
        index=times.index,
    )


def test_det_rates(
    ds_dets, df, df_counter, vis, scale_factor, thresh=12000, deg_bel_sac=0, n_boot=1000
):

    site = _site_boot(ds_dets, df, df_counter)  # day-block bootstrap for this site

    # --- 1. Overall Detection Rate ---
    det_rate, ci_overall = site.overall()

    # --- 2. SAC Detection Rate ---
    mask_sac_counter = df_counter.delta_t_sac < deg_bel_sac
    mask_sac_df = df.delta_t_sac < deg_bel_sac
    det_rate_sac, ci_sac = site.rate(mask_sac_df, mask_sac_counter)

    # --- 3. SAC + Visible Detection Rate ---
    counter_vis_range = _vis_range(df_counter.time, vis)
    df_vis_range = _vis_range(df.time, vis)

    counter_is_visible = counter_vis_range.isnull() | (counter_vis_range >= thresh)
    df_is_visible = df_vis_range.isnull() | (df_vis_range >= thresh)

    # Combine masks to get the final boolean arrays
    mask_vis_counter = counter_is_visible & mask_sac_counter
    mask_vis_df = df_is_visible & mask_sac_df

    det_rate_sac_when_vis, ci_vis = site.rate(mask_vis_df, mask_vis_counter)

    # --- Output ---
    print(
        f"..Overall detection rate: {det_rate:.2%} (95% CI: {ci_overall[0]:.2%} - {ci_overall[1]:.2%})"
    )
    print(
        f"..Detection rate when SAC: {det_rate_sac:.2%} (95% CI: {ci_sac[0]:.2%} - {ci_sac[1]:.2%})"
    )
    print(
        f"..Detection rate when SAC (visible): {det_rate_sac_when_vis:.2%} (95% CI: {ci_vis[0]:.2%} - {ci_vis[1]:.2%})"
    )

    return (
        (det_rate, ci_overall),
        (det_rate_sac, ci_sac),
        (det_rate_sac_when_vis, ci_vis),
    )


# def test_det_rates(ds_dets, df, df_counter, vis, scale_factor, thresh=12000):
#     deg_bel_sac = -5

#     det_rate = (~ds_dets.flag_rejected).mean().compute().item()

#     approx_n_satisfying_sac = (df_counter.delta_t_sac < deg_bel_sac).sum() * scale_factor
#     det_rate_sac = (df.delta_t_sac < deg_bel_sac).sum() / approx_n_satisfying_sac

#     counter_vis_range = df_counter.time.dt.round("h").map(lambda t: vis.vertical_visibility.sel(time=t).item())
#     df_vis_range = df.time.dt.round("h").map(lambda t: vis.vertical_visibility.sel(time=t).item())

#     counter_is_visible = counter_vis_range.isnull() | (counter_vis_range >= thresh)
#     df_is_visible = df_vis_range.isnull() | (df_vis_range >= thresh)
#     approx_n_satisfying_sac_when_vis = (counter_is_visible & (df_counter.delta_t_sac < deg_bel_sac)).sum() * scale_factor
#     det_rate_sac_when_vis = ((df_is_visible & (df.delta_t_sac < deg_bel_sac)).sum()) / approx_n_satisfying_sac_when_vis

#     print(f"..Overall detection rate: {det_rate:.1%}")
#     print(f"..Detection rate when SAC: {det_rate_sac:.1%}")
#     print(f"..Detection rate when SAC (visible): {det_rate_sac_when_vis:.1%}")

#     return det_rate, det_rate_sac, det_rate_sac_when_vis

print("SIRTA:")
test_det_rates(ds_dets, df, df_counter, vis, scale_factor)
print("\nCOBALT:")
test_det_rates(
    ds_dets_cobalt, df_cobalt, df_counter_cobalt, vis_cobalt, scale_factor_cobalt
)


# # %%
# ds_sirta = load_image_data()
# # %%
# from transitrails.camera.load_image_data import load_image_data, index_trail
# import datetime as dt
# import matplotlib.pyplot as plt


# df_should_have_seen = df_counter[counter_is_visible & (df_counter.delta_t_sac<-5)].sample(20, random_state=0)
# fig, axs = plt.subplots(10, 2, figsize=(6, 8))
# iter_axs = iter(axs.flatten())

# for _, row in df_should_have_seen.iterrows():
#     ax=next(iter_axs)
#     ds_im = index_trail(ds_sirta, row.icao, row.date)
#     ax.imshow(ds_im.image)
#     det = index_trail(ds_dets, row.icao, row.date)
#     print(f"Detection: {det.flag_rejected.compute().item()}")
#     flag_rejected = det.flag_rejected.compute().item() ==1
#     flag_noisy = det.flag_noise_too_high.compute().item() ==1
#     flag_no_signal = det.flag_no_signal.compute().item() ==1
#     flag_front_at_edge = det.flag_front_at_edge.compute().item() ==1
#     flag_too_far_from_aircraft = det.flag_too_far_from_aircraft.compute().item() ==1
#     flag_too_short = det.flag_too_short.compute().item() ==1

#     flags = []
#     if flag_noisy:
#         flags.append("noisy")
#     if flag_no_signal:
#         flags.append("no_signal")
#     if flag_front_at_edge:
#         flags.append("front_at_edge")
#     if flag_too_far_from_aircraft:
#         flags.append("too_far_from_aircraft")
#     if flag_too_short:
#         flags.append("too_short")

#     flags = ", ".join(flags)
#     ax.set_title(f"{row.icao} {row.date} - SAC: {row.delta_t_sac:.1f} K; Detected: {bool(1-det.flag_rejected.compute().item())} {f'\nFlags: {flags}' if flags else ''}", fontsize=6)
#     ax.axis("off")

# fig.savefig("paper/extras/sac_lowcloudiness_examples.pdf")

# # %%
# %%
# Only open the 2024-25 files and only pull out the lowest cloud base; opening
# every file's backscatter profiles with open_mfdataset took ~7 min.
ceilometer_data = RAW_DIR / "ceilometer/sirta/sirta-lufft-chm15k_B"
ceilometer_files = sorted(
    f for year in [2024, 2025] for f in (ceilometer_data / str(year)).glob("*.nc")
)
cbh = xr.concat(
    [xr.open_dataset(f).cloud_base_height.isel(layer=0).load() for f in ceilometer_files],
    dim="time",
).sortby("time")
cbh = cbh.where(cbh.time.dt.year.isin([2024, 2025]), drop=True)

cbh = cbh.resample(time="1h").min()
vis = cbh.to_dataset().rename({"cloud_base_height": "vertical_visibility"})


# %%
threshs = np.arange(0, 15001, 1000)

drs_sirta = []
drs_sirta_low = []
drs_sirta_high = []
drs_cobalt = []
drs_cobalt_low = []
drs_cobalt_high = []

drs_sirta_sac = []
drs_sirta_sac_low = []
drs_sirta_sac_high = []
drs_cobalt_sac = []
drs_cobalt_sac_low = []
drs_cobalt_sac_high = []

drs_sirta_wellbel = []
drs_sirta_wellbel_low = []
drs_sirta_wellbel_high = []
drs_cobalt_wellbel = []
drs_cobalt_wellbel_low = []
drs_cobalt_wellbel_high = []

for thresh in threshs:
    _, _, (dr_sirta, (dr_sirta_low, dr_sirta_high)) = test_det_rates(
        ds_dets, df, df_counter, vis, scale_factor, thresh, 999
    )
    drs_sirta.append(dr_sirta)
    drs_sirta_low.append(dr_sirta_low)
    drs_sirta_high.append(dr_sirta_high)

    _, _, (dr_sirta, (dr_sirta_low, dr_sirta_high)) = test_det_rates(
        ds_dets, df, df_counter, vis, scale_factor, thresh
    )
    drs_sirta_sac.append(dr_sirta)
    drs_sirta_sac_low.append(dr_sirta_low)
    drs_sirta_sac_high.append(dr_sirta_high)

    _, _, (dr_sirta, (dr_sirta_low, dr_sirta_high)) = test_det_rates(
        ds_dets, df, df_counter, vis, scale_factor, thresh, -5
    )
    drs_sirta_wellbel.append(dr_sirta)
    drs_sirta_wellbel_low.append(dr_sirta_low)
    drs_sirta_wellbel_high.append(dr_sirta_high)

    _, _, (dr_cobalt, (dr_cobalt_low, dr_cobalt_high)) = test_det_rates(
        ds_dets_cobalt,
        df_cobalt,
        df_counter_cobalt,
        vis_cobalt,
        scale_factor_cobalt,
        thresh,
        999,
    )
    drs_cobalt.append(dr_cobalt)
    drs_cobalt_low.append(dr_cobalt_low)
    drs_cobalt_high.append(dr_cobalt_high)

    _, _, (dr_cobalt, (dr_cobalt_low, dr_cobalt_high)) = test_det_rates(
        ds_dets_cobalt,
        df_cobalt,
        df_counter_cobalt,
        vis_cobalt,
        scale_factor_cobalt,
        thresh,
    )
    drs_cobalt_sac.append(dr_cobalt)
    drs_cobalt_sac_low.append(dr_cobalt_low)
    drs_cobalt_sac_high.append(dr_cobalt_high)

    _, _, (dr_cobalt, (dr_cobalt_low, dr_cobalt_high)) = test_det_rates(
        ds_dets_cobalt,
        df_cobalt,
        df_counter_cobalt,
        vis_cobalt,
        scale_factor_cobalt,
        thresh,
        -5,
    )
    drs_cobalt_wellbel.append(dr_cobalt)
    drs_cobalt_wellbel_low.append(dr_cobalt_low)
    drs_cobalt_wellbel_high.append(dr_cobalt_high)

drs_sirta = np.array(drs_sirta) * 100
drs_sirta_low = np.array(drs_sirta_low) * 100
drs_sirta_high = np.array(drs_sirta_high) * 100
drs_cobalt = np.array(drs_cobalt) * 100
drs_cobalt_low = np.array(drs_cobalt_low) * 100
drs_cobalt_high = np.array(drs_cobalt_high) * 100

drs_cobalt_sac = np.array(drs_cobalt_sac) * 100
drs_cobalt_sac_low = np.array(drs_cobalt_sac_low) * 100
drs_cobalt_sac_high = np.array(drs_cobalt_sac_high) * 100
drs_sirta_sac = np.array(drs_sirta_sac) * 100
drs_sirta_sac_low = np.array(drs_sirta_sac_low) * 100
drs_sirta_sac_high = np.array(drs_sirta_sac_high) * 100

drs_cobalt_wellbel = np.array(drs_cobalt_wellbel) * 100
drs_cobalt_wellbel_low = np.array(drs_cobalt_wellbel_low) * 100
drs_cobalt_wellbel_high = np.array(drs_cobalt_wellbel_high) * 100
drs_sirta_wellbel = np.array(drs_sirta_wellbel) * 100
drs_sirta_wellbel_low = np.array(drs_sirta_wellbel_low) * 100
drs_sirta_wellbel_high = np.array(drs_sirta_wellbel_high) * 100


fig, (ax, ax_hist) = plt.subplots(
    2, 1, figsize=(8.4 / 2.54, 8 / 2.54), height_ratios=[3, 1.3], sharex=True
)
ax.errorbar(
    threshs / 1000 - 0.05,
    drs_cobalt,
    yerr=[drs_cobalt - drs_cobalt_low, drs_cobalt_high - drs_cobalt],
    fmt="o:",
    label="\\textbf{{COBALT}}",
    color="C0",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1,
)
ax.errorbar(
    threshs / 1000 - 0.05,
    drs_cobalt_sac,
    yerr=[drs_cobalt_sac - drs_cobalt_sac_low, drs_cobalt_sac_high - drs_cobalt_sac],
    fmt="o--",
    label="Below SAC",
    color="C0",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1,
)
ax.errorbar(
    threshs / 1000 - 0.05,
    drs_cobalt_wellbel,
    yerr=[
        drs_cobalt_wellbel - drs_cobalt_wellbel_low,
        drs_cobalt_wellbel_high - drs_cobalt_wellbel,
    ],
    fmt="o-",
    label="$>$5\\,K below SAC",
    color="C0",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1,
)


ax.errorbar(
    threshs / 1000 + 0.05,
    drs_sirta,
    yerr=[drs_sirta - drs_sirta_low, drs_sirta_high - drs_sirta],
    fmt="o:",
    label="\\textbf{{SIRTA}}",
    color="C1",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1.5,
)
ax.errorbar(
    threshs / 1000 + 0.05,
    drs_sirta_sac,
    yerr=[drs_sirta_sac - drs_sirta_sac_low, drs_sirta_sac_high - drs_sirta_sac],
    fmt="o--",
    label="Below SAC",
    color="C1",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1.5,
)
ax.errorbar(
    threshs / 1000 + 0.05,
    drs_sirta_wellbel,
    yerr=[
        drs_sirta_wellbel - drs_sirta_wellbel_low,
        drs_sirta_wellbel_high - drs_sirta_wellbel,
    ],
    fmt="o-",
    label="$>$5\\,K below SAC",
    color="C1",
    capsize=1.5,
    markersize=1,
    linewidth=1,
    zorder=1.5,
)


ax.set_xlabel("Cloud Base Height Threshold (km)")
ax.set_ylabel("Detection Rate (\%)")
ax.legend(loc="lower right", ncol=2, fontsize=6)
ax.set_ylim(0, None)
ax.set_xticks(range(0, 16))


mask_cobalt = (
    vis_cobalt.time.to_series()
    .between(pd.Timestamp("2024-11-01T00:00"), pd.Timestamp("2025-11-01T00:00"))
    .values
)
mask_sirta = (
    vis.time.to_series()
    .between(pd.Timestamp("2024-11-01T00:00"), pd.Timestamp("2025-11-01T00:00"))
    .values
)

uncharacterised_cobalt = (
    1
    - (mask_cobalt & vis_cobalt.vertical_visibility.notnull()).sum().values
    / mask_cobalt.sum()
)
uncharacterised_sirta = (
    1 - (mask_sirta & vis.vertical_visibility.notnull()).sum().values / mask_sirta.sum()
)

ax_hist.hist(
    vis_cobalt.vertical_visibility.where(mask_cobalt, np.nan).values / 1000,
    bins=np.arange(0, 15.25, 0.5),
    color=None,
    alpha=0.2,
    weights=100
    * np.ones_like(vis_cobalt.vertical_visibility.values)
    / mask_cobalt.sum(),
    linewidth=0.5,
    edgecolor="C0",
    label=f"COBALT ({uncharacterised_cobalt*100:.0f}\,\% no detected cloud)",
)
ax_hist.hist(
    vis.vertical_visibility.where(mask_sirta, np.nan).values / 1000,
    bins=np.arange(0, 15.25, 0.5),
    color=None,
    alpha=0.2,
    weights=100 * np.ones_like(vis.vertical_visibility.values) / mask_sirta.sum(),
    linewidth=0.5,
    edgecolor="C1",
    label=f"SIRTA ({uncharacterised_sirta*100:.0f}\,\% no detected cloud)",
)
ax_hist.set_yscale("log")
ax_hist.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
ax_hist.legend()

ax_hist.set_xlabel("Cloud Base Height (km)")
ax_hist.set_ylabel("Fraction of time (\%)")


ax.set_title("(a)", loc="left", fontsize=8)
ax_hist.set_title("(b)", loc="left", fontsize=8)

fig.savefig("paper/output/detection_rate_vs_visibility.pdf")


# %%
# ====================================================================
# Table Generation: Unfiltered vs. Maximum Ceilometer Filtering (with CIs)
# ====================================================================

print("\nCalculating Table Values with 95% CIs (This will take a few seconds)...")
thresh_max = 15000


# --- Helper Functions ---
site_cob = _site_boot(ds_dets_cobalt, df_cobalt, df_counter_cobalt)
site_sir = _site_boot(ds_dets, df, df_counter)


def _fmt(result):
    """(point, (lo, hi)) as a percentage string with its day-block 95% CI."""
    pt, (lo, hi) = result
    return f"{pt*100:.1f} ({lo*100:.1f}--{hi*100:.1f})"


# --- 1. Pre-compute Visibility Masks ---
# COBALT
cobalt_counter_vis_range = _vis_range(df_counter_cobalt.time, vis_cobalt)
cobalt_df_vis_range = _vis_range(df_cobalt.time, vis_cobalt)
mask_vis_cob_count = cobalt_counter_vis_range.isnull() | (
    cobalt_counter_vis_range >= thresh_max
)
mask_vis_cob_df = cobalt_df_vis_range.isnull() | (cobalt_df_vis_range >= thresh_max)

# SIRTA
sirta_counter_vis_range = _vis_range(df_counter.time, vis)
sirta_df_vis_range = _vis_range(df.time, vis)
mask_vis_sir_count = sirta_counter_vis_range.isnull() | (
    sirta_counter_vis_range >= thresh_max
)
mask_vis_sir_df = sirta_df_vis_range.isnull() | (sirta_df_vis_range >= thresh_max)

# --- 2. Calculate Unfiltered Rates ---
# COBALT
cobalt_all_unfilt = _fmt(site_cob.overall())
cobalt_sac_unfilt = _fmt(site_cob.rate(df_cobalt.delta_t_sac < 0, df_counter_cobalt.delta_t_sac < 0))
cobalt_10_unfilt = _fmt(site_cob.rate(df_cobalt.delta_t_sac < -5, df_counter_cobalt.delta_t_sac < -5))

# SIRTA
sirta_all_unfilt = _fmt(site_sir.overall())
sirta_sac_unfilt = _fmt(site_sir.rate(df.delta_t_sac < 0, df_counter.delta_t_sac < 0))
sirta_10_unfilt = _fmt(site_sir.rate(df.delta_t_sac < -5, df_counter.delta_t_sac < -5))

# --- 3. Calculate Maximum Filtering Rates ---
# COBALT
cobalt_all_filt = _fmt(site_cob.rate(mask_vis_cob_df, mask_vis_cob_count))
cobalt_sac_filt = _fmt(site_cob.rate(
    mask_vis_cob_df & (df_cobalt.delta_t_sac < 0),
    mask_vis_cob_count & (df_counter_cobalt.delta_t_sac < 0),
))
cobalt_10_filt = _fmt(site_cob.rate(
    mask_vis_cob_df & (df_cobalt.delta_t_sac < -5),
    mask_vis_cob_count & (df_counter_cobalt.delta_t_sac < -5),
))

# SIRTA
sirta_all_filt = _fmt(site_sir.rate(mask_vis_sir_df, mask_vis_sir_count))
sirta_sac_filt = _fmt(site_sir.rate(
    mask_vis_sir_df & (df.delta_t_sac < 0),
    mask_vis_sir_count & (df_counter.delta_t_sac < 0),
))
sirta_10_filt = _fmt(site_sir.rate(
    mask_vis_sir_df & (df.delta_t_sac < -5),
    mask_vis_sir_count & (df_counter.delta_t_sac < -5),
))

# --- 4. Thermodynamic Baselines (No CIs needed here, simple population fraction) ---
cobalt_sac_sat_flights = (df_counter_cobalt.delta_t_sac < 0).mean() * 100
sirta_sac_sat_flights = (df_counter.delta_t_sac < 0).mean() * 100
cobalt_sac_sat_flights_high = (df_counter_cobalt.delta_t_sac_low < 0).mean() * 100
sirta_sac_sat_flights_high = (df_counter.delta_t_sac_low < 0).mean() * 100
cobalt_sac_sat_flights_low = (df_counter_cobalt.delta_t_sac_high < 0).mean() * 100
sirta_sac_sat_flights_low = (df_counter.delta_t_sac_high < 0).mean() * 100


cobalt_sac_sat_dets = (df_cobalt.delta_t_sac < 0).mean() * 100
sirta_sac_sat_dets = (df.delta_t_sac < 0).mean() * 100
cobalt_sac_sat_dets_high = (df_cobalt.delta_t_sac_low < 0).mean() * 100
sirta_sac_sat_dets_high = (df.delta_t_sac_low < 0).mean() * 100
cobalt_sac_sat_dets_low = (df_cobalt.delta_t_sac_high < 0).mean() * 100
sirta_sac_sat_dets_low = (df.delta_t_sac_high < 0).mean() * 100

# --- 5. Ambient ISSR, alone and jointly with SAC (with CIs, as for the rates above) ---
# 0.9779: Teoh et al. (2022) ERA5 RHi correction; 0.9: looser cut
issr_rows = []
for rhi_cut in [1.0, 0.9779, 0.9]:
    issr_rows.append(
        (
            rhi_cut,
            _fmt(site_cob.frac_cf(df_counter_cobalt.rhi > rhi_cut)),
            _fmt(site_sir.frac_cf(df_counter.rhi > rhi_cut)),
            _fmt(site_cob.frac_det(df_cobalt.rhi > rhi_cut)),
            _fmt(site_sir.frac_det(df.rhi > rhi_cut)),
            _fmt(site_cob.frac_cf((df_counter_cobalt.rhi > rhi_cut) & (df_counter_cobalt.delta_t_sac < 0))),
            _fmt(site_sir.frac_cf((df_counter.rhi > rhi_cut) & (df_counter.delta_t_sac < 0))),
            _fmt(site_cob.frac_det((df_cobalt.rhi > rhi_cut) & (df_cobalt.delta_t_sac < 0))),
            _fmt(site_sir.frac_det((df.rhi > rhi_cut) & (df.delta_t_sac < 0))),
            _fmt(site_cob.cond_cf(df_counter_cobalt.rhi > rhi_cut, df_counter_cobalt.delta_t_sac < 0)),
            _fmt(site_sir.cond_cf(df_counter.rhi > rhi_cut, df_counter.delta_t_sac < 0)),
        )
    )


# ====================================================================
# Print Output for LaTeX
# ====================================================================

print("\n" + "=" * 80)
print("             COPY BELOW INTO LATEX")
print("=" * 80)
tee = Tee(TABLES_DIR / "ceilometer.tex")
print(r"\multicolumn{3}{l}{\textbf{Unfiltered (All Sky Conditions)}} \\")
print(f"All flights yielding detection & {cobalt_all_unfilt} & {sirta_all_unfilt} \\\\")
print(
    f"Flights with \\(T < T_\\text{{SAC}}\\) yielding detection & {cobalt_sac_unfilt} & {sirta_sac_unfilt} \\\\"
)
print(
    f"Flights with \\(T < (T_\\text{{SAC}} - \\text{{5~K}})\\) yielding detection & {cobalt_10_unfilt} & {sirta_10_unfilt} \\\\"
)
print(r"\addlinespace")
print(r"\multicolumn{3}{l}{\textbf{Maximum Ceilometer Filtering (Clear Sky Proxy)}} \\")
print(f"All flights yielding detection & {cobalt_all_filt} & {sirta_all_filt} \\\\")
print(
    f"Flights with \\(T < T_\\text{{SAC}}\\) yielding detection & {cobalt_sac_filt} & {sirta_sac_filt} \\\\"
)
print(
    f"Flights with \\(T < (T_\\text{{SAC}} - \\text{{5~K}})\\) yielding detection & {cobalt_10_filt} & {sirta_10_filt} \\\\"
)
print(r"\middlehline")
print(r"\multicolumn{3}{l}{\textbf{Thermodynamic Baseline}} \\")
print(
    f"\\% of flights where SAC satisfied & {cobalt_sac_sat_flights:.0f} ({cobalt_sac_sat_flights_low:.0f}, {cobalt_sac_sat_flights_high:.0f}) & {sirta_sac_sat_flights:.0f} ({sirta_sac_sat_flights_low:.0f}, {sirta_sac_sat_flights_high:.0f}) \\\\"
)
print(
    f"\\% of detections where SAC satisfied & {cobalt_sac_sat_dets:.0f} ({cobalt_sac_sat_dets_low:.0f}, {cobalt_sac_sat_dets_high:.0f}) & {sirta_sac_sat_dets:.1f} ({sirta_sac_sat_dets_low:.1f}, {sirta_sac_sat_dets_high:.1f}) \\\\"
)
for (
    rhi_cut,
    cobalt_issr_flights,
    sirta_issr_flights,
    cobalt_issr_dets,
    sirta_issr_dets,
    cobalt_issr_sac_flights,
    sirta_issr_sac_flights,
    cobalt_issr_sac_dets,
    sirta_issr_sac_dets,
    cobalt_issr_given_sac,
    sirta_issr_given_sac,
) in issr_rows:
    print(r"\addlinespace")
    print(
        f"\\% of flights in ISSR (RHi \\(>\\) {rhi_cut:g}) & {cobalt_issr_flights} & {sirta_issr_flights} \\\\"
    )
    print(
        f"\\% of detections in ISSR (RHi \\(>\\) {rhi_cut:g}) & {cobalt_issr_dets} & {sirta_issr_dets} \\\\"
    )
    print(
        f"\\% of flights where SAC satisfied and in ISSR (RHi \\(>\\) {rhi_cut:g}) & {cobalt_issr_sac_flights} & {sirta_issr_sac_flights} \\\\"
    )
    print(
        f"\\% of detections where SAC satisfied and in ISSR (RHi \\(>\\) {rhi_cut:g}) & {cobalt_issr_sac_dets} & {sirta_issr_sac_dets} \\\\"
    )
    print(
        f"\\% of SAC-satisfying flights in ISSR (RHi \\(>\\) {rhi_cut:g}) & {cobalt_issr_given_sac} & {sirta_issr_given_sac} \\\\"
    )
tee.close()
print("=" * 80 + "\n")
# %%
