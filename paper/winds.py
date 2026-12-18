# %%
from transitrails.paths import OUTPUT_DIR
from calendar import c
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm, Normalize
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D
import xarray as xr

from transitrails.camera.load_image_data import index_trail
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

# %%
OUTPUT = OUTPUT_DIR
# camera: (source, arguslib campaign, output file tag)
CAMERAS = {
    "srf02-01": ("SIRTA", "SIRTA", "sirta"),
    **{cam: ("COBALT", "COBALT", f"cobalt_{cam}") for cam in ["3-7", "5-1", "5-3", "5-4"]},
}

dfs = []
for cam, (source, _, tag) in CAMERAS.items():
    df_cam = pd.read_parquet(OUTPUT / f"measured_detections_{tag}_xarray.pq")
    df_met = pd.read_parquet(OUTPUT / f"detection_meteorology_{tag}_xarray.pq")
    df_cam = df_cam.merge(df_met, on=["icao", "time"], how="left", suffixes=("", "_met"))
    df_cam["source"] = source
    df_cam["camera"] = cam
    dfs.append(df_cam)
df = pd.concat(dfs, ignore_index=True)


df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
df["p_i_sat"] = p_i_0_murphy_koop(df.t)
df["rhi"] = df.p_wv / df.p_i_sat
    
    


df['rhi_bin'] = pd.cut(df.rhi, bins=np.arange(0, 1.5, 0.1), include_lowest=True)
df['t_bin'] = pd.cut(df.t, bins=np.arange(204, 225, 2), include_lowest=True)
df_medians = df[df.t_bin.notnull()]
median_in_bin = df_medians.groupby([df_medians.t_bin, df_medians.rhi_bin]).apply(lambda x: x.contrail_lifetime_s.median())
df_medians['bin_median'] = df_medians.apply(lambda row: median_in_bin.loc[row.t_bin, row.rhi_bin], axis=1)

df = df.merge(df_medians[['camera', 'icao', 'time', 'bin_median']], on=['camera', 'icao', 'time'], how='left')


ds_dets = {
    cam: xr.open_mfdataset(
        str(OUTPUT / f"detections_{tag}_*.nc"),
        preprocess=lambda ds: ds.drop_vars("index"),
        combine="nested",
        concat_dim="index",
    )
    for cam, (_, _, tag) in CAMERAS.items()
}


# %%
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import csat2.misc.time
from tqdm import tqdm
from trackerlib.locations import COBALTFlightLocs
from arguslib.aircraft import AutomaticADSBAircraftInterface
from arguslib.camera import UndistortedCamera
from arguslib.misc.geo import ft_to_km
from transitrails.camera.aircraft_camera import get_aircraft_camera, get_air_heading

KNOTS_TO_MPS = 0.514444
# Strips were cut pad px either side of the track and neg_x_extension px back along it
STRIP_PX = {"SIRTA": (55, 400), "COBALT": (100, 1000)}
MODE_S_VARS = ["gs", "tas", "track", "true_heading"]

N_WORKERS = 8  # each holds a day of flight data (~1-2 GB)

ais = {
    cam: AutomaticADSBAircraftInterface(UndistortedCamera.from_config(campaign, cam))
    for cam, (_, campaign, _) in CAMERAS.items()
}
# from_config takes ~2 s, so build each strip camera once and reuse it
strip_cams = {cam: UndistortedCamera.from_config(campaign, cam) for cam, (_, campaign, _) in CAMERAS.items()}

ds_dets = {
    cam: ds[["icao", "time", "trail_mask", "peak_xs", "flag_rejected"]].load()
    for cam, ds in ds_dets.items()
}
det_index = {}
for cam, ds in ds_dets.items():
    for k, (icao, t, rejected) in enumerate(
        zip(ds.icao.values, ds.time.values, ds.flag_rejected.values)
    ):
        if not rejected:
            det_index.setdefault((cam, icao, pd.Timestamp(t)), k)


def fit_trail_bearing(cam, y, peak_x, alt_km, pad_px, neg_x_extension_px):
    """Bearing of a straight line through the detected trail centreline at
    flight level, pointing from its old end towards the aircraft, with the
    bearing's standard error (both degrees) and the trail length (km)."""
    # Detection y runs back along the trail from the aircraft: it is the strip
    # camera's x axis, and peak_x its y axis.
    lla = [
        cam.iead_to_lla(*cam.pix_to_iead(pad_px + neg_x_extension_px - yy, pad_px + xx, altitude=alt_km))
        for yy, xx in zip(y, peak_x)
    ]
    lon = np.array([p.lon for p in lla])
    lat = np.array([p.lat for p in lla])
    pts = np.stack([
        (lon - lon.mean()) * 111.111 * np.cos(np.radians(lat.mean())),
        (lat - lat.mean()) * 111.111,
    ], axis=1)
    _, _, (along, across) = np.linalg.svd(pts, full_matrices=False)
    if along @ (pts[np.argmin(y)] - pts[np.argmax(y)]) < 0:
        along = -along
    s = pts @ along
    # peak_x is whole pixels, so the scatter about the line is at least that rounding
    rounding_km = np.ptp(s) / np.ptp(y) / np.sqrt(12)
    scatter_km = max(np.std(pts @ across, ddof=2), rounding_km)
    se = scatter_km / np.sqrt(np.sum((s - s.mean()) ** 2))
    return np.degrees(np.arctan2(along[0], along[1])) % 360, np.degrees(se), np.ptp(s)


def process_date(date):
    rows = []
    year, doy = csat2.misc.time.date_to_doy(date.year, date.month, date.day)
    # Load the day directly rather than via ai.load_flight_data: the Fleet doesn't
    # pass extra Mode-S variables through, and nothing here needs its trail tracker.
    fl = COBALTFlightLocs(year, doy, wind_data=True, wind_filter_window=10, data_vars=MODE_S_VARS)
    for ai in ais.values():
        ai.fleet.flightlocs = fl
    # Every camera shares the day's flight data, so any fleet gives the same ids
    ids = ais["srf02-01"].fleet.get_ids()
    for row in df[df.time.dt.date == date].itertuples():
        ai, ds = ais[row.camera], ds_dets[row.camera]
        pad_px, neg_x_extension_px = STRIP_PX[row.source]
        t = row.time.to_pydatetime()
        i = ids.index(row.icao)
        slot = (t.hour * 3600 + t.minute * 60 + t.second) // ai.fleet.time_resolution
        mode_s = {
            v: float(np.ma.filled(fl.data[v][i, slot], np.nan))
            for v in MODE_S_VARS + ["wind_u", "wind_v"]
        }

        k = det_index[(row.camera, row.icao, row.time)]
        mask = ds.trail_mask.values[k].astype(bool)
        cam = get_aircraft_camera(
            t, ai, row.icao, pad_px=pad_px, neg_x_extension_px=neg_x_extension_px,
            strip_camera=strip_cams[row.camera],
        )
        alt_km = ft_to_km(ai.fleet.interpolate_position(row.icao, t)[2])
        trail_heading, trail_heading_se, trail_length_km = fit_trail_bearing(
            cam, ds.y.values[mask], ds.peak_xs.values[k][mask], alt_km, pad_px, neg_x_extension_px
        )
        rows.append(
            dict(
                camera=row.camera,
                icao=row.icao,
                time=row.time,
                **mode_s,
                air_heading=get_air_heading(ai.fleet, row.icao, t),
                trail_heading=trail_heading,
                trail_heading_se=trail_heading_se,
                trail_length_km=trail_length_km,
            )
        )
    return rows


# Workers are forked, so they inherit df, ds_dets and the cameras without pickling them
dates = sorted(df.time.dt.date.unique())
with ProcessPoolExecutor(N_WORKERS, mp_context=multiprocessing.get_context("fork")) as pool:
    rows = [r for day in tqdm(pool.map(process_date, dates), total=len(dates)) for r in day]

df = df.merge(pd.DataFrame(rows), on=["camera", "icao", "time"], how="left")
# sirta_with_winds.pq is the SIRTA-only version, still read by tilted_detection.py etc.
df[["source", "camera", "icao", "time", "u", "v", *pd.DataFrame(rows).columns.drop(["camera", "icao", "time"])]].to_parquet(
    OUTPUT_DIR / "camera_with_winds.pq"
)


# %%
import seaborn as sns

df = pd.read_parquet(OUTPUT_DIR / "camera_with_winds.pq")


def components(u, v, bearing):
    """Components of the wind (u, v) along a bearing and to its right."""
    b = np.radians(bearing)
    return u * np.sin(b) + v * np.cos(b), u * np.cos(b) - v * np.sin(b)


# Mode-S along-heading wind carries the TAS error, the cross-heading wind the heading error.
df["par_hdg_acft"], df["perp_hdg_acft"] = components(df.wind_u, df.wind_v, df.true_heading)
df["par_hdg_era"], df["perp_hdg_era"] = components(df.u, df.v, df.true_heading)

# A contrail lies along the aircraft's motion through the air, so the wind across it is
# exactly the groundspeed across it.
df["perp_trail_cam"] = df.gs * KNOTS_TO_MPS * np.sin(np.radians(df.track - df.trail_heading))
df["perp_trail_cam_uncertainty"] = (
    df.gs * KNOTS_TO_MPS * np.abs(np.cos(np.radians(df.track - df.trail_heading)))
    * np.radians(df.trail_heading_se)
)
df["perp_trail_acft"] = components(df.wind_u, df.wind_v, df.trail_heading)[1]
df["perp_trail_era"] = components(df.u, df.v, df.trail_heading)[1]

well_measured = df.perp_trail_cam_uncertainty < 1.0


def annotate(ax, x, y):
    ok = x.notnull() & y.notnull()
    d = (y - x)[ok]
    r_sq = np.corrcoef(x[ok], y[ok])[0, 1] ** 2
    ax.text(
        0.05, 0.95,
        f"bias {d.mean():+.1f} m/s\nRMSD {np.sqrt((d**2).mean()):.1f} m/s\nr$^2$ = {r_sq:.2f}\nn = {ok.sum()}",
        va="top", transform=ax.transAxes, fontsize="small",
    )


panels = [
    (df, "par_hdg_era", "par_hdg_acft"),
    (df, "perp_hdg_era", "perp_hdg_acft"),
    (df[well_measured], "perp_trail_era", "perp_trail_cam"),
    (df[well_measured], "perp_trail_acft", "perp_trail_cam"),
]
labels = {
    "par_hdg_acft": "Mode-S along-heading\nwind (m/s)",
    "par_hdg_era": "ERA5 along-heading wind (m/s)",
    "perp_hdg_acft": "Mode-S cross-heading\nwind (m/s)",
    "perp_hdg_era": "ERA5 cross-heading wind (m/s)",
    "perp_trail_cam": "Cross-trail wind\nfrom camera (m/s)",
    "perp_trail_era": "ERA5 cross-trail wind (m/s)",
    "perp_trail_acft": "Mode-S cross-trail wind (m/s)",
}

fig, axs = plt.subplots(2, 2, figsize=(12.5 / 2.54, 12.5 / 2.54), constrained_layout=True)
lim = 75
for ax, letter, (data, x, y) in zip(axs.flatten(), "abcd", panels):
    sns.histplot(data, x=x, y=y, bins=(np.linspace(-lim, lim, 61), np.linspace(-lim, lim, 61)), ax=ax)
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    annotate(ax, data[x], data[y])
    ax.set_title(f"({letter})", loc="left", fontsize="small")
    ax.set_xlabel(labels[x])
    ax.set_ylabel(labels[y])

fig.savefig("paper/output/wind_comparison.pdf")
# %%
# Angular error delta in the Mode-S airspeed orientation, positive when the reported
# heading is clockwise of true. A heading rotated by delta adds a cross-heading wind
# error of -v_acft sin(delta) (to the left), and only ~v_acft delta^2 / 2 along heading.
def wrap(angle):
    return (angle + 180) % 360 - 180


tas = df.tas * KNOTS_TO_MPS
ok = df[["u", "v", "wind_u", "wind_v", "tas"]].notnull().all(axis=1)
d_perp = (df.perp_hdg_acft - df.perp_hdg_era)[ok]

# 1. From the mean cross-heading bias
delta_bias = np.degrees(np.arcsin(-d_perp.mean() / tas[ok].mean()))

# 2. Per detection: the heading for which ERA5's wind would be exactly right
gs = df.gs * KNOTS_TO_MPS
track = np.radians(df.track)
era_heading = np.degrees(np.arctan2(gs * np.sin(track) - df.u, gs * np.cos(track) - df.v))
delta_each = wrap(df.true_heading - era_heading)[ok]

# 3. Regression of the cross-heading error on airspeed (a rotation scales with v_acft)
slope, intercept = np.polyfit(tas[ok], d_perp, 1)

# 4. Camera: the contrail lies along the true air motion, independent of ERA5
cam_ok = well_measured & df.trail_heading.notnull()
delta_cam = wrap(df.true_heading - df.trail_heading)[cam_ok]
delta_cam = delta_cam[delta_cam.abs() < 10]

print(f"From mean cross-heading bias ({d_perp.mean():+.2f} m/s at {tas[ok].mean():.0f} m/s): delta = {delta_bias:.2f} deg")
print(
    f"Per detection vs ERA5: median {delta_each.median():.2f} deg "
    f"(IQR {delta_each.quantile(0.25):.2f} to {delta_each.quantile(0.75):.2f}), n = {len(delta_each)}"
)
print(f"Regression on airspeed: delta = {np.degrees(-slope):.2f} deg (intercept {intercept:+.2f} m/s)")
print(
    f"Camera trail orientation: median {delta_cam.median():.2f} deg "
    f"(IQR {delta_cam.quantile(0.25):.2f} to {delta_cam.quantile(0.75):.2f}), n = {len(delta_cam)}"
)
print(f"Implied along-heading bias v_acft(1 - cos delta): {(tas[ok] * (1 - np.cos(np.radians(delta_bias)))).mean():.2f} m/s")
