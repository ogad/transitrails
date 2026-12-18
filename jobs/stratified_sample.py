# %% Stratify based on SAC, Ceilometer, and Detection outcome, for manual labelling

from transitrails.paths import OUTPUT_DIR, RAW_DIR
from matplotlib import markers
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import xarray as xr

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.load_detection_data import read_monthly_data
from transitrails.camera import load_image_data, get_number_of_images
from scipy.optimize import curve_fit, minimize

from transitrails.sac import t_crit_sac_as_sampled
from transitrails import ceilometer

# Which sites' samples to (re)write. Both were redrawn on 2026-11-24 (COBALT from
# the all-camera counterfactual; both on the pressure-dependent SAC) for a joint
# relabelling session. The 2025 samples and labels are in jobs/output/archive/.
WRITE_SITES = ["cobalt", "sirta"]
# COBALT strata use the same pressure-dependent SAC as paper/ceilometer_response.py and
# paper/detection_performance.py, and the common observation window.
COBALT_WINDOW = (pd.Timestamp("2024-11-01"), pd.Timestamp("2025-11-01"))


def t_crit_varied_g(df, eta):
    # The threshold these strata were drawn on: RHi passed to pycontrails as if
    # it were liquid RH, 0.5-3 K too warm (transitrails.sac). Kept so the script
    # reproduces the drawn sample; analysis cells use transitrails.sac.t_crit_sac.
    return t_crit_sac_as_sampled(df.t, df.rhi, df.pressure * 100, eta=eta)


def load_data():
    outdir = OUTPUT_DIR

    df_sirta = pd.read_parquet(OUTPUT_DIR / "measured_detections_sirta_xarray.pq")

    df_met_sirta = pd.read_parquet(OUTPUT_DIR / "detection_meteorology_sirta_xarray.pq")
    df_sirta = df_sirta.merge(
            df_met_sirta, on=["icao", "time"], how="left", suffixes=("", "_met")
        )
    df_sirta["p_wv"] = df_sirta.pressure * df_sirta.q / (0.622 + (1 - 0.622) * df_sirta.q) * 100
    df_sirta["p_i_sat"] = p_i_0_murphy_koop(df_sirta.t)
    df_sirta["rhi"] = df_sirta.p_wv / df_sirta.p_i_sat



    df_counter_sirta = pd.read_parquet(outdir / "counterfactual_meteorology_sirta.pq")
    df_counter_sirta["p_wv"] = (
        df_counter_sirta.pressure * df_counter_sirta.q / (0.622 + (1 - 0.622) * df_counter_sirta.q) * 100
    )
    df_counter_sirta["p_i_sat"] = p_i_0_murphy_koop(df_counter_sirta.t)
    df_counter_sirta["rhi"] = df_counter_sirta.p_wv / df_counter_sirta.p_i_sat

    # Same pressure-dependent SAC as the analysis (was a fixed G = 1.64 Pa/K,
    # which moved 14% of the 2025 SIRTA sample across strata when re-binned).
    for d in (df_sirta, df_counter_sirta):
        d['t_crit_central'] = t_crit_varied_g(d, eta=0.3)
        d['t_crit_low'] = t_crit_varied_g(d, eta=0.4)
        d['t_crit_high'] = t_crit_varied_g(d, eta=0.2)
        d['delta_t_sac'] = d.t - d.t_crit_central

    scale_factor_sirta = get_number_of_images("srf02-01") / len(df_counter_sirta)




    # ds_cobalt = load_image_data("COBALT")

    dfs_cobalt = []
    for cam in ['3-7', '5-1', '5-3', '5-4']:
        df_cobalt = pd.read_parquet(OUTPUT_DIR / f"measured_detections_cobalt_{cam}_xarray.pq")


        df_met_cobalt = pd.read_parquet(OUTPUT_DIR / f"detection_meteorology_cobalt_{cam}_xarray.pq")
        df_cobalt = df_cobalt.merge(
                df_met_cobalt, on=["icao", "time"], how="left", suffixes=("", "_met")
            )

        df_cobalt["p_wv"] = df_cobalt.pressure * df_cobalt.q / (0.622 + (1 - 0.622) * df_cobalt.q) * 100
        df_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_cobalt.t)
        df_cobalt["rhi"] = df_cobalt.p_wv / df_cobalt.p_i_sat

        dfs_cobalt.append(df_cobalt)

    df_cobalt = pd.concat(dfs_cobalt, ignore_index=True)

    df_counter_cobalt = pd.read_parquet(outdir / "counterfactual_meteorology_cobalt.pq")

    df_counter_cobalt["p_wv"] = (
        df_counter_cobalt.pressure * df_counter_cobalt.q / (0.622 + (1 - 0.622) * df_counter_cobalt.q) * 100
    )
    df_counter_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_counter_cobalt.t)
    df_counter_cobalt["rhi"] = df_counter_cobalt.p_wv / df_counter_cobalt.p_i_sat

    df_cobalt = df_cobalt[df_cobalt.time.between(*COBALT_WINDOW, inclusive="left")].copy()
    df_counter_cobalt = df_counter_cobalt[df_counter_cobalt.time.between(*COBALT_WINDOW, inclusive="left")].copy()

    for d in (df_cobalt, df_counter_cobalt):
        d['t_crit_central'] = t_crit_varied_g(d, eta=0.3)
        d['t_crit_low'] = t_crit_varied_g(d, eta=0.4)
        d['t_crit_high'] = t_crit_varied_g(d, eta=0.2)
        d['delta_t_sac'] = d.t - d.t_crit_central

    scale_factor_cobalt = get_number_of_images("COBALT") / len(df_counter_cobalt)

    return (df_sirta, df_cobalt), (df_counter_sirta, df_counter_cobalt), (scale_factor_sirta, scale_factor_cobalt)




(df_sirta, df_cobalt), (df_counter_sirta, df_counter_cobalt), (scale_factor_sirta, scale_factor_cobalt) = load_data()

# Match to the second: with four cameras, the same aircraft often appears in
# another camera within the same minute.
df_counter_cobalt['is_det'] = df_counter_cobalt.icao.str.cat( df_counter_cobalt.time.dt.strftime("%Y-%m-%dT%H%M%S")).isin(df_cobalt.icao.str.cat( df_cobalt.time.dt.strftime("%Y-%m-%dT%H%M%S")))
df_counter_sirta['is_det'] = df_counter_sirta.icao.str.cat( df_counter_sirta.date.dt.strftime("%Y-%m-%dT%H%M%S")).isin(df_sirta.icao.str.cat( df_sirta.time.dt.strftime("%Y-%m-%dT%H%M%S"))) # nb. deliberately different variable name for time

# %% Load ceilometer visibility data
vis = ceilometer.sirta_vertical_visibility().to_dataset()

def load_cobalt_vis():
    dfs = Path(RAW_DIR / "lidarnet_low_cloud/boscombe-down/").glob("*.pq")
    df_vis = pd.concat([pd.read_parquet(f) for f in dfs], ignore_index=True)
    df_vis = df_vis.sort_values('time').reset_index(drop=True)
    df_vis['lowest_cloud_km'] *= 1000
    df_vis = df_vis.rename(columns={'lowest_cloud_km': 'vertical_visibility'})
    df_vis['vertical_visibility'] = df_vis['vertical_visibility'].where(df_vis['qc_flag'] == 0, np.nan)
    df_vis['ceilometer_mask'] = df_vis['qc_flag'] == 0
    vis_cobalt = xr.Dataset(
        {
            "vertical_visibility": (("time"), df_vis['vertical_visibility'].values),
            "ceilometer_mask": (("time"), df_vis['ceilometer_mask'].values.astype(bool))
        },
        coords={
            "time": pd.to_datetime(df_vis['time'].values)
        }
    )
    return vis_cobalt

vis_cobalt = load_cobalt_vis()

dict_vis = {
    "sirta": vis,
    "cobalt": vis_cobalt
}

# NOTE: this was erroneous - sirta visibility is coming from cobalt.
# df_counter_sirta['vis_range'] = df_counter_sirta.date.dt.round("h").map(lambda t: vis_cobalt.vertical_visibility.sel(time=t).item())
# df_sirta['vis_range'] = df_sirta.time.dt.round("h").map(lambda t: vis_cobalt.vertical_visibility.sel(time=t).item()) # nb. deliberately different variable name for time
df_counter_sirta['vis_range'] = df_counter_sirta.date.dt.round("h").map(lambda t: vis.vertical_visibility.sel(time=t).item())
df_sirta['vis_range'] = df_sirta.time.dt.round("h").map(lambda t: vis.vertical_visibility.sel(time=t).item()) # nb. deliberately different variable name for time

df_counter_cobalt['vis_range'] = df_counter_cobalt.time.dt.round("h").map(lambda t: vis_cobalt.vertical_visibility.sel(time=t).item())
df_cobalt['vis_range'] = df_cobalt.time.dt.round("h").map(lambda t: vis_cobalt.vertical_visibility.sel(time=t).item())

df_counter_sirta['is_vis'] = df_counter_sirta.vis_range.notnull()
df_counter_cobalt['is_vis'] = df_counter_cobalt.vis_range.notnull()
df_sirta['is_vis'] = df_sirta.vis_range.notnull()
df_cobalt['is_vis'] = df_cobalt.vis_range.notnull()


df_counter_sirta['is_sac'] = np.where(df_counter_sirta.delta_t_sac.between(-5, 0), 1, np.where(df_counter_sirta.delta_t_sac < -5, 2, 0))
df_counter_cobalt['is_sac'] = np.where(df_counter_cobalt.delta_t_sac.between(-5, 0), 1, np.where(df_counter_cobalt.delta_t_sac < -5, 2, 0))
df_sirta['is_sac'] = np.where(df_sirta.delta_t_sac.between(-5, 0), 1, np.where(df_sirta.delta_t_sac < -5, 2, 0))
df_cobalt['is_sac'] = np.where(df_cobalt.delta_t_sac.between(-5, 0), 1, np.where(df_cobalt.delta_t_sac < -5, 2, 0))

# %%
# bins
print("Visible and just SAC and Det:        COBALT:", f"{len(df_cobalt.query("is_vis and is_sac==1")):5d}", "   SIRTA: ", f"{len(df_sirta.query("is_vis and is_sac==1")):5d}")
print("Visible and just SAC and NoDet:      COBALT:", f"{len(df_counter_cobalt.query("is_vis and is_sac==1 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("is_vis and is_sac==1 and not is_det")):5d}")
print("Visible and very SAC and Det:        COBALT:", f"{len(df_cobalt.query("is_vis and is_sac==2")):5d}", "   SIRTA: ", f"{len(df_sirta.query("is_vis and is_sac==2")):5d}")
print("Visible and very SAC and NoDet:      COBALT:", f"{len(df_counter_cobalt.query("is_vis and is_sac==2 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("is_vis and is_sac==2 and not is_det")):5d}")
print("Visible and not SAC and Det:         COBALT:", f"{len(df_cobalt.query("is_vis and is_sac==0")):5d}", "   SIRTA: ", f"{len(df_sirta.query("is_vis and is_sac==0")):5d}")
print("Visible and not SAC and NoDet:       COBALT:", f"{len(df_counter_cobalt.query("is_vis and is_sac==0 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("is_vis and is_sac==0 and not is_det")):5d}")
print("Not Visible and just SAC and Det:    COBALT:", f"{len(df_cobalt.query("not is_vis and is_sac==1")):5d}", "   SIRTA: ", f"{len(df_sirta.query("not is_vis and is_sac==1")):5d}")
print("Not Visible and just SAC and NoDet:  COBALT:", f"{len(df_counter_cobalt.query("not is_vis and is_sac==1 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("not is_vis and is_sac==1 and not is_det")):5d}")
print("Not Visible and very SAC and Det:    COBALT:", f"{len(df_cobalt.query("not is_vis and is_sac==2")):5d}", "   SIRTA: ", f"{len(df_sirta.query("not is_vis and is_sac==2")):5d}")
print("Not Visible and very SAC and NoDet:  COBALT:", f"{len(df_counter_cobalt.query("not is_vis and is_sac==2 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("not is_vis and is_sac==2 and not is_det")):5d}")
print("Not Visible and not SAC and Det:     COBALT:", f"{len(df_cobalt.query("not is_vis and is_sac==0")):5d}", "   SIRTA: ", f"{len(df_sirta.query("not is_vis and is_sac==0")):5d}")
print("Not Visible and not SAC and NoDet:   COBALT:", f"{len(df_counter_cobalt.query("not is_vis and is_sac==0 and not is_det")):5d}", "   SIRTA: ", f"{len(df_counter_sirta.query("not is_vis and is_sac==0 and not is_det")):5d}")

# %% Sample 100 from each bin, where fewer than 100, sample all and sample additional from the "visible and just SAC and NoDet" bin to make up the difference.
sample_size = 100
df_sampled_cobalt = pd.DataFrame()
bin_sizes_cobalt = {}
n_extra = 0
for bin_name, df_bin in [
    ("Vis_JustSAC_Det", df_cobalt.query("is_vis and is_sac==1")), 
    # LEAVE TO END TO OVERSAMPLE: ("Vis_JustSAC_NoDet", df_counter_cobalt.query("is_vis and is_sac==1 and not is_det")), 
    ("Vis_VerySAC_Det", df_cobalt.query("is_vis and is_sac==2")), 
    ("Vis_VerySAC_NoDet", df_counter_cobalt.query("is_vis and is_sac==2 and not is_det")), 
    ("Vis_NotSAC_Det", df_cobalt.query("is_vis and is_sac==0")), 
    ("Vis_NotSAC_NoDet", df_counter_cobalt.query("is_vis and is_sac==0 and not is_det")), 
    ("NotVis_JustSAC_Det", df_cobalt.query("not is_vis and is_sac==1")), 
    ("NotVis_JustSAC_NoDet", df_counter_cobalt.query("not is_vis and is_sac==1 and not is_det")), 
    ("NotVis_VerySAC_Det", df_cobalt.query("not is_vis and is_sac==2")), 
    ("NotVis_VerySAC_NoDet", df_counter_cobalt.query("not is_vis and is_sac==2 and not is_det")), 
    ("NotVis_NotSAC_Det", df_cobalt.query("not is_vis and is_sac==0")), 
    ("NotVis_NotSAC_NoDet", df_counter_cobalt.query("not is_vis and is_sac==0 and not is_det"))]:
    
    bin_sizes_cobalt[bin_name] = len(df_bin)
    if len(df_bin) >= sample_size:
        df_bin_sample = df_bin.sample(n=sample_size, random_state=42)
        df_bin_sample['bin'] = bin_name
        df_sampled_cobalt = pd.concat([df_sampled_cobalt, df_bin_sample])
    else:
        df_bin_sample = df_bin
        df_bin_sample['bin'] = bin_name
        df_sampled_cobalt = pd.concat([df_sampled_cobalt, df_bin_sample])
        n_extra += sample_size - len(df_bin)

sample_size = sample_size + n_extra
bin_name, df_bin = ("Vis_JustSAC_NoDet", df_counter_cobalt.query("is_vis and is_sac==1 and not is_det"))
bin_sizes_cobalt[bin_name] = len(df_bin)
df_bin_sample = df_bin.sample(n=sample_size, random_state=42)
df_bin_sample['bin'] = bin_name
df_sampled_cobalt = pd.concat([df_sampled_cobalt, df_bin_sample])

# %% Sample 100 from each bin, where fewer than 100, sample all and sample additional from the "visible and just SAC and NoDet" bin to make up the difference.
sample_size = 100
df_sampled_sirta = pd.DataFrame()
bin_sizes_sirta = {}
n_extra = 0
for bin_name, df_bin in [
    ("Vis_JustSAC_Det", df_sirta.query("is_vis and is_sac==1")), 
    # LEAVE TO END TO OVERSAMPLE: ("Vis_JustSAC_NoDet", df_counter_sirta.query("is_vis and is_sac==1 and not is_det")), 
    ("Vis_VerySAC_Det", df_sirta.query("is_vis and is_sac==2")), 
    ("Vis_VerySAC_NoDet", df_counter_sirta.query("is_vis and is_sac==2 and not is_det")), 
    ("Vis_NotSAC_Det", df_sirta.query("is_vis and is_sac==0")), 
    ("Vis_NotSAC_NoDet", df_counter_sirta.query("is_vis and is_sac==0 and not is_det")), 
    ("NotVis_JustSAC_Det", df_sirta.query("not is_vis and is_sac==1")), 
    ("NotVis_JustSAC_NoDet", df_counter_sirta.query("not is_vis and is_sac==1 and not is_det")), 
    ("NotVis_VerySAC_Det", df_sirta.query("not is_vis and is_sac==2")), 
    ("NotVis_VerySAC_NoDet", df_counter_sirta.query("not is_vis and is_sac==2 and not is_det")), 
    ("NotVis_NotSAC_Det", df_sirta.query("not is_vis and is_sac==0")), 
    ("NotVis_NotSAC_NoDet", df_counter_sirta.query("not is_vis and is_sac==0 and not is_det"))]:
    
    bin_sizes_sirta[bin_name] = len(df_bin)
    if len(df_bin) >= sample_size:
        df_bin_sample = df_bin.sample(n=sample_size, random_state=42)
        df_bin_sample['bin'] = bin_name
        df_sampled_sirta = pd.concat([df_sampled_sirta, df_bin_sample])
    else:
        df_bin_sample = df_bin
        df_bin_sample['bin'] = bin_name
        df_sampled_sirta = pd.concat([df_sampled_sirta, df_bin_sample])
        n_extra += sample_size - len(df_bin)

sample_size = sample_size + n_extra
bin_name, df_bin = ("Vis_JustSAC_NoDet", df_counter_sirta.query("is_vis and is_sac==1 and not is_det"))
bin_sizes_sirta[bin_name] = len(df_bin)
df_bin_sample = df_bin.sample(n=sample_size, random_state=42)
df_bin_sample['bin'] = bin_name
df_sampled_sirta = pd.concat([df_sampled_sirta, df_bin_sample])
df_sampled_sirta['time'] = np.where(df_sampled_sirta.time.isnull(), df_sampled_sirta.date, df_sampled_sirta.time)  # nb. deliberately different variable name for time

# %%
print("COBALT bin sizes:", bin_sizes_cobalt)
print("COBALT sampled per bin:", df_sampled_cobalt.bin.value_counts().to_dict())
print("SIRTA bin sizes:", bin_sizes_sirta)
print("SIRTA sampled per bin:", df_sampled_sirta.bin.value_counts().to_dict())
if "cobalt" in WRITE_SITES:
    pd.DataFrame.from_dict(bin_sizes_cobalt, orient='index', columns=['count']).to_parquet(OUTPUT_DIR / "stratified_sample_bin_sizes_cobalt.pq", index=True)
    df_sampled_cobalt.to_parquet(OUTPUT_DIR / "stratified_sample_cobalt.pq", index=True)
if "sirta" in WRITE_SITES:
    pd.DataFrame.from_dict(bin_sizes_sirta, orient='index', columns=['count']).to_parquet(OUTPUT_DIR / "stratified_sample_bin_sizes_sirta_corr.pq", index=True)
    # Name read by paper/detection_performance.py (was written as *_corr.pq)
    df_sampled_sirta.to_parquet(OUTPUT_DIR / "stratified_sample_sirta.pq", index=True)

# %%
