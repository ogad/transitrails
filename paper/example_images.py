# %%
"""
Example contrails seen by the SIRTA camera and by Sentinel-2, each with the
modelled optical thickness along the trail.

Each image is resampled onto contrail age, so the image and its sparkline share
one axis. Age is the time since the aircraft passed each point of the trail:
    camera     -- the same mapping as jobs/measure_detection_length.py: the
                  ADS-B track (advected by the aircraft-reported wind)
                  projected into the trail-following camera, with age zero at
                  the front of the detected trail.
    Sentinel-2 -- distance behind the young end of the annotated contrail
                  (the `x`, `y` columns of the collocation table), divided by
                  the speed at which the aircraft leaves contrail advected by
                  the IAGOS wind (ground speed - along-track wind), to match
                  the DryAdvection lifetime (see sentinel_case).

The marker on each image is the observed lifetime: the catalogued camera
detection, or the DryAdvection lifetime of the Sentinel-2 annotation
(lifetime_dry_advection, paper/data/sentinel2_lifetimes.csv).

The sparkline is the numerical model at the ambient conditions of that
contrail (ERA5 for the camera, IAGOS for Sentinel-2) with the paper baseline
(single-stage mixing, beta = 0.8, nvPM EI = 1e16 /kg).

Prep stages are cached in paper/cache/example_images/. Sentinel-2 true-colour
images (L1C TCI, ~100 MB per tile) are downloaded from the public Google Cloud
bucket into S2_DIR if they are not there already.
"""
from transitrails.paths import OUTPUT_DIR, RAW_DIR
import functools
import json
import urllib.request
from pathlib import Path

import imagecodecs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib import patheffects
from pyproj import Proj
from scipy.ndimage import map_coordinates
from shapely.geometry import shape

from paper.sat_lifetimes import load_collocations

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "paper/cache/example_images"
CACHE.mkdir(parents=True, exist_ok=True)
S2_DIR = RAW_DIR / "sentinel2_tci"

# Trail-following camera strips (jobs/measure_detection_length.py): the
# aircraft sits PAD px from the front of the strip, which extends NEG_EXT px
# behind it.
CAMERAS = {
    "srf02-01": dict(site="SIRTA", pad=55, neg_ext=400, tag="sirta"),
    **{
        cam: dict(site="COBALT", pad=100, neg_ext=1000, tag=f"cobalt_{cam}")
        for cam in ["3-7", "5-1", "5-3", "5-4"]
    },
}
S2_RES = 10.0  # m, TCI pixel size
S2_GAMMA = 1.6  # display gamma for the Sentinel-2 true-colour image

BETA = 0.8
MODEL = dict(
    mixing_model="single_stage",
    beta=BETA,
    tau_m=(60 / 7000) ** (1 / BETA),
    nvPM_EI=1e16,  # read via the "nvPM_" particle-mode prefix; 1e16 is also the default
)

# One row per lifetime band: a camera detection (camera, icao, image time), a
# Sentinel-2 case (row index in sat_lifetimes.SAT_CSV). Bands, with t_obs the observed
# lifetime and t_subl the analytical sublimation time (manuscript):
#   short   t_obs < 12 s and t_subl < 30 s
#   medium  t_obs > 12 s and t_subl < 30 s
#   long    t_subl > 30 s (modelled initially persistent side)
# 12 s is where the two components of the joint bi-exponential lifetime fit
# (paper/bi_exponential.py) have equal density: 12.2 s for COBALT's fraction,
# 15.3 s for SIRTA's, 11.9 s for equal fractions. 30 s is the t_subl split used
# for the observed lifetimes in the manuscript. Within a band, cases were
# chosen for a
# clear trail whose detected or annotated end is where it fades, not for
# agreement with the model.
ROWS = [
    dict(cam=("srf02-01", "405456", "2025-04-01 09:24:02"), s2=346),
    dict(cam=("srf02-01", "aacc5b", "2025-05-30 11:16:02"), s2=643),
    # ERA5 RHi 99.8%: the analytical t_subl is ~6 h. A cold, drier
    # alternative: ("srf02-01", "4b1886", "2025-01-13 09:12:02"), 207 K, 41%.
    dict(cam=("srf02-01", "4005bb", "2025-10-07 14:28:02"), s2=568),
]
# Alternative with the COBALT cameras, whose strips are ~10 m per pixel
# against ~50 m at SIRTA. Their long trails are often cut off at the end of the
# strip (~50 s).
ROWS_COBALT = [
    dict(cam=("5-3", "a50adc", "2025-04-12 06:32:30"), s2=346),
    dict(cam=("5-1", "3c6566", "2025-03-01 08:57:20"), s2=643),
    dict(cam=("5-1", "3c5b31", "2025-01-03 09:41:45"), s2=568),
]
# Both cameras and Sentinel-2 in each lifetime band.
ROWS_INTERLEAVED = [
    dict(cams=[r["cam"], rc["cam"]], s2=r["s2"]) for r, rc in zip(ROWS, ROWS_COBALT)
]
TAU_LIM = (0, 7)
# One age axis for every panel, up to the end of a COBALT strip (~50 s).
AGE_RANGE = (-2, 50)
# Every image shows +-CROSS_HALF_WIDTH_KM across the trail in a box of this
# height/width ratio. True aspect at 240 m/s would need +-0.8 km, so the
# images are stretched across the trail by ~1.6x (0.8/0.5, scaled by each
# case's along-track speed relative to 240 m/s).
CROSS_HALF_WIDTH_KM = 0.5
IMAGE_BOX_ASPECT = 2 * 0.8 / ((AGE_RANGE[1] - AGE_RANGE[0]) * 0.24)


# %% ------------------------------------------------------------------ camera
@functools.cache
def _camera_images(camera):
    from transitrails.camera.load_image_data import load_image_data

    return load_image_data(camera)


@functools.cache
def _camera_catalogue(camera):
    from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

    out = OUTPUT_DIR
    tag = CAMERAS[camera]["tag"]
    d = pd.read_parquet(out / f"measured_detections_{tag}_xarray.pq")
    m = pd.read_parquet(out / f"detection_meteorology_{tag}_xarray.pq")
    d = d.merge(m, on=["icao", "time"], how="left", suffixes=("", "_met"))
    p_wv = d.pressure * d.q / (0.622 + (1 - 0.622) * d.q) * 100
    d["rhi"] = p_wv / p_i_0_murphy_koop(d.t)
    return d


def prep_camera(camera, icao, time):
    time = pd.Timestamp(time)
    cfg = CAMERAS[camera]
    front_px = cfg["pad"] + cfg["neg_ext"]  # raw column of the aircraft
    cache = CACHE / f"camera_{camera}_{icao}_{time:%Y%m%dT%H%M%S}.npz"
    if cache.exists():
        return dict(np.load(cache))

    from arguslib import AutomaticADSBAircraftInterface, UndistortedCamera
    from transitrails.camera.aircraft_camera import get_aircraft_camera
    cat = _camera_catalogue(camera)
    row = cat[(cat.icao == icao) & (cat.time == time)].iloc[0]

    ds = _camera_images(camera)
    sel = ((ds.time == np.datetime64(time)) & (ds.icao == icao)).compute()
    image = ds.image.isel(index=np.flatnonzero(sel.values)[0]).values  # (x, y, rgb)

    det = xr.open_dataset(OUTPUT_DIR / f"detections_{cfg['tag']}_{time:%Y_%m}.nc")
    det = det.isel(index=np.flatnonzero(((det.time == np.datetime64(time)) & (det.icao == icao)).values)[0])
    y = det.y.values  # front_px ... -pad, distance behind the aircraft in px
    mask = det.trail_mask.values.astype(bool)
    start_y, end_y = y[mask].min(), y[mask].max()

    cam = UndistortedCamera.from_config(cfg["site"], camera)
    aci = AutomaticADSBAircraftInterface(cam)
    dtime = time.to_pydatetime()
    aci.load_flight_data(dtime)
    cam_acft = get_aircraft_camera(dtime, aci, icao, pad_px=cfg["pad"], neg_x_extension_px=cfg["neg_ext"])
    pos, age_s = aci.get_trail_positions(dtime, tlen=300, winds="aircraft", wind_filter=10, include_time=True)[icao]
    trail_py, trail_px = cam_acft.target_pix(pos).T
    _, _, dist_km = pos[-1].target_ead(pos).T
    # The ADS-B slot ages count from the last slot, not from the image time,
    # while the appended current position has age 0. Shift the slot points by
    # the time since the last slot (2 s for images at hh:mm:02); without this
    # every age, and the catalogued lifetimes, come out 2 s short.
    res = aci.fleet.time_resolution
    since_slot = (dtime.hour * 3600 + dtime.minute * 60 + dtime.second) % res
    age_s = np.asarray(age_s, dtype=float).copy()
    age_s[:-1] += since_slot

    # Age of each image column j (raw y index): the y coordinate is
    # front_px - j, and the measurement anchors age zero at the trail front.
    j = np.arange(image.shape[1])
    q = j + start_y
    order = np.argsort(trail_py)
    age_col = np.interp(q, trail_py[order], age_s[order], left=np.nan, right=np.nan)
    dist_col = np.interp(q, trail_py[order], dist_km[order], left=np.nan, right=np.nan)
    # Ahead of the aircraft the track has no age: extend it linearly with the
    # spacing at the front, so the image can show a little sky ahead.
    ok = np.flatnonzero(np.isfinite(age_col))
    j0, j1 = ok[-1], ok[-1] - 5
    slope = (age_col[j0] - age_col[j1]) / (j0 - j1)
    dslope = (dist_col[j0] - dist_col[j1]) / (j0 - j1)
    ahead = j > j0
    age_col[ahead] = age_col[j0] + slope * (j[ahead] - j0)
    dist_col[ahead] = dist_col[j0] + dslope * (j[ahead] - j0)

    out = dict(
        image=image.astype(np.float32),
        age_col=age_col,
        km_per_px=np.nanmedian(np.abs(np.diff(dist_col))),
        front_col=front_px - start_y,
        end_col=front_px - end_y,
        pad=cfg["pad"],
        lifetime=row.contrail_lifetime_s,
        T=row.t,
        RHi=row.rhi,
        p=row.pressure * 100,
    )
    np.savez(cache, **out)
    return out


# %% --------------------------------------------------------------- Sentinel-2
@functools.cache
def _s2_catalogue():
    """Collocation table with both lifetimes; `lifetime` is length / speed."""
    return load_collocations(lifetime="length_speed")


def sentinel_case(i, lifetime="dry_advection"):
    """Prepared Sentinel-2 case with its age axis and observed lifetime.

    length_speed: age = distance behind the young end / ground speed, and the
        catalogued lifetime (annotation length / ground speed).
    dry_advection: age = distance / (ground speed - along-track wind), the
        rate at which the aircraft moves away from contrail advected by the
        IAGOS wind, and the DryAdvection lifetime. Over the 195 annotated
        cases, polygon extent / that speed reproduces lifetime_dry_advection
        (r = 0.999, median -0.1 s, IQR +-1 s): the DryAdvection age runs to the
        far end of the polygon, ~300 m past the catalogued length.
    """
    d = dict(prep_sentinel(i))
    if lifetime == "length_speed":
        return d
    r = _s2_catalogue().loc[i]
    h = np.deg2rad(r.heading)
    u_along = r.eastward_wind_iagos * np.sin(h) + r.northward_wind_iagos * np.cos(h)
    d["age_col"] = d["s_m"] / (r.ground_speed_AC - u_along)
    d["lifetime"] = r.lifetime_dry_advection
    return d


def _utm(crs):
    code = int(crs.split(":")[1])
    south = "+south " if code > 32700 else ""
    return Proj(f"+proj=utm +zone={code % 100} {south}+datum=WGS84 +units=m")


def _tci_path(r):
    """Download the L1C true-colour image for a catalogue row, if needed."""
    S2_DIR.mkdir(parents=True, exist_ok=True)
    dest = S2_DIR / f"{r.scene_id}_TCI.jp2"
    if dest.exists():
        return dest
    prefix = r.base_url.replace("gs://gcp-public-data-sentinel-2/", "") + "/GRANULE/"
    api = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o"
    with urllib.request.urlopen(f"{api}?prefix={prefix}&fields=items(name)") as f:
        names = [it["name"] for it in json.load(f)["items"]]
    (name,) = [n for n in names if n.endswith("_TCI.jp2")]
    urllib.request.urlretrieve(f"https://storage.googleapis.com/gcp-public-data-sentinel-2/{name}", dest)
    return dest


def prep_sentinel(i, s_ahead_m=3000, s_behind_m=25000, half_width_m=3000):
    cache = CACHE / f"sentinel_{i}.npz"
    if cache.exists():
        return dict(np.load(cache))

    r = _s2_catalogue().loc[i]
    proj = _utm(r.crs)
    geom = shape(json.loads(r.contrail_label))
    # Vertices of every part (some annotations are MultiPolygons).
    parts = getattr(geom, "geoms", [geom])
    X, Y = proj(*np.concatenate([np.asarray(g.exterior.coords) for g in parts]).T)

    # Strip axis: from the young end (x, y) to the farthest annotated vertex.
    p0 = np.array([r.x, r.y])
    d = np.hypot(X - p0[0], Y - p0[1])
    far = np.array([X[d.argmax()], Y[d.argmax()]])
    u = (far - p0) / np.linalg.norm(far - p0)
    n = np.array([-u[1], u[0]])

    s = np.arange(-s_ahead_m, s_behind_m + S2_RES, S2_RES)
    c = np.arange(-half_width_m, half_width_m + S2_RES, S2_RES)
    S, C = np.meshgrid(s, c)
    gx = p0[0] + S * u[0] + C * n[0]
    gy = p0[1] + S * u[1] + C * n[1]
    xmin, xmax, ymin, ymax = json.loads(r.extent)
    col = (gx - xmin) / S2_RES - 0.5
    row = (ymax - gy) / S2_RES - 0.5

    tci = imagecodecs.jpeg2k_decode(_tci_path(r).read_bytes())
    strip = np.stack(
        [map_coordinates(tci[..., k], [row, col], order=1, cval=0) for k in range(3)], axis=-1
    )

    poly_s = (X - p0[0]) * u[0] + (Y - p0[1]) * u[1]
    poly_c = (X - p0[0]) * n[0] + (Y - p0[1]) * n[1]
    out = dict(
        image=strip,  # (cross, along, rgb), uint8
        s_m=s,
        c_m=c,
        age_col=s / r.ground_speed_AC,
        poly_age=poly_s / r.ground_speed_AC,
        poly_c=poly_c,
        lifetime=r.lifetime,
        T=r.air_temperature_iagos,
        RHi=r.rhi_iagos,
        p=r.air_pressure,
    )
    np.savez(cache, **out)
    return out


# %% ------------------------------------------------------------------ model
def t_subl(d):
    """Analytical sublimation time t_subl (s), as in the manuscript
    (eq. sublimation_point_timing; paper/tsubl_heatmap.py). The numerical
    model's optical thickness reaches zero ~15% later."""

    from paper.tsubl_heatmap import sublimation_time

    args = [np.atleast_1d(float(d[k])) for k in ("T", "RHi", "p")]
    return float(sublimation_time(*args)[0])


def _mark_tau_at_obs(ax, m, t_obs, xmax, overlay):
    """Red dot on the modelled tau curve at the observed lifetime, labelled
    with the modelled tau there."""
    if t_obs > xmax:
        return
    tau = float(np.interp(t_obs, m["time"], m["tau"], right=0.0))
    if overlay:
        ax.plot([t_obs, t_obs], [tau, TAU_LIM[1]], color="C3", lw=0.6, ls=":", zorder=5)
    ax.plot(t_obs, tau, marker="o", ms=3, mfc="C3", mec="w", mew=0.5, ls="none",
            clip_on=False, zorder=7)
    # Red like the dot, so the value reads as the dot's and not t_subl's.
    halo = "w" if overlay else "none"
    text = dict(color="C3", path_effects=[patheffects.withStroke(linewidth=0.8, foreground=halo)])
    # Near the right edge, put the label on the left so it stays clear of the
    # t_subl value written at the edge.
    left = t_obs > 0.7 * xmax
    ax.annotate(rf"$\tau = {tau:.2f}$", (t_obs, tau), xytext=(-2 if left else 2, 1.5),
                textcoords="offset points", ha="right" if left else "left", va="bottom",
                fontsize="small", **text)


def _t_subl_label(ts):
    if not np.isfinite(ts):  # ice saturation never reached: never sublimates
        return r"$\infty$"
    if ts < 120:
        return f"{ts:.0f} s"
    if ts < 3600:
        return f"{ts / 60:.0f} min"
    return f"{ts / 3600:.0f} h"


def _mark_t_subl(ax, d, xmax, label_inside=True):
    """White up-triangle on the tau = 0 baseline at t_subl. Past the axis end,
    a right-pointing triangle sits at the edge; its value is written beside it
    (label_inside) or left for the caller to put elsewhere. Returns the value
    label when t_subl is off the axis, else None."""
    ts = t_subl(d)
    style = dict(ms=3.5, mfc="w", mec="k", mew=0.4, ls="none", clip_on=False, zorder=6)
    if np.isfinite(ts) and ts <= xmax:
        ax.plot(ts, 0, marker="^", **style)
        return None
    label = _t_subl_label(ts)
    ax.plot(xmax, 0, marker=">", **style)
    if label_inside:
        ax.annotate(label, (xmax, 0), xytext=(-4, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize="small", color="w",
                    path_effects=[patheffects.withStroke(linewidth=1.1, foreground="k")])
    return label


def model_tau(T, RHi, p):
    cache = CACHE / f"model_{T:.2f}_{RHi:.3f}_{p:.0f}.npz"
    if cache.exists():
        return dict(np.load(cache))
    from transitrails.model import ContrailSimulation

    res = ContrailSimulation(T_a=T, RHi_a=RHi, pressure=p, **MODEL).run()
    od = res.optical_depth_results
    out = dict(time=np.asarray(od["time"]), tau=np.asarray(od["optical_depth"]))
    np.savez(cache, **out)
    return out


# %% ---------------------------------------------------------------- figure
def _resample(image, age_col, ages):
    """Nearest image column for each age (no blending of pixels)."""
    order = np.argsort(age_col)
    a, j = age_col[order], np.arange(len(age_col))[order]
    ok = np.isfinite(a)
    cols = np.interp(ages, a[ok], j[ok], left=np.nan, right=np.nan)
    out = np.full(image.shape[:1] + ages.shape + image.shape[2:], np.nan)
    has = np.isfinite(cols)
    out[:, has] = image[:, np.round(cols[has]).astype(int)]
    return out


def _speed_km_s(d):
    """Along-track km per second of contrail age in the image."""
    if "km_per_px" in d:  # camera
        s_per_px = np.nanmedian(np.abs(np.diff(d["age_col"])))
        return float(d["km_per_px"]) / s_per_px
    return S2_RES / 1000 / float(np.diff(d["age_col"])[0])


def camera_panel(d, ages, half_km):
    image = np.clip(d["image"], 0, 1)
    # Centre on the trail: the brightest row (green) along the detected part.
    cols = np.arange(int(d["end_col"]), int(d["front_col"]))
    pad = int(d["pad"])
    rows = np.arange(pad - 20, pad + 21)
    green = image[np.ix_(rows, cols, [1])][..., 0]
    centre = rows[np.argmax(green.mean(axis=1) - np.median(green))]
    half = int(round(half_km / float(d["km_per_px"])))
    padded = np.pad(image, ((half, half), (0, 0), (0, 0)), constant_values=np.nan)
    strip = padded[centre : centre + 2 * half + 1]
    return _resample(strip, d["age_col"], ages)


def sentinel_panel(d, ages, half_km):
    keep = np.abs(d["c_m"]) <= half_km * 1000
    # The L1C true-colour image (TCI) as ESA renders it (B04/B03/B02
    # top-of-atmosphere reflectance scaled linearly to 8 bits), brightened
    # only by a gamma applied equally to all three bands, as image viewers do
    # for dark scenes. The bands are recorded fractions of a second apart, so
    # the aircraft and the young contrail appear as offset red/green/blue copies.
    rgb = (d["image"][keep].astype(float) / 255) ** (1 / S2_GAMMA)
    rgb[(d["image"][keep] == 0).all(axis=-1)] = np.nan  # outside the tile
    return _resample(rgb, d["age_col"], ages)


def plot(rows=ROWS):
    fig = plt.figure(figsize=(16 / 2.54, 10.5 / 2.54))
    gs = fig.add_gridspec(
        2 * len(rows), 2, height_ratios=[0.9, 1.2] * len(rows)
    )
    letters = iter("abcdef")
    sites = {CAMERAS[row["cam"][0]]["site"] for row in rows}
    cam_title = f"{sites.pop()} camera" if len(sites) == 1 else "Ground-based cameras"
    for r, row in enumerate(rows):
        # ~0.04 s per sample, finer than a COBALT or Sentinel-2 pixel
        ages = np.linspace(*AGE_RANGE, 1300)
        cases = [
            (cam_title, "camera", prep_camera(*row["cam"]), camera_panel),
            ("Sentinel-2", "sentinel", sentinel_case(row["s2"]), sentinel_panel),
        ]
        for c, (name, kind, d, panel) in enumerate(cases):
            half = CROSS_HALF_WIDTH_KM
            extent_c = [-half, half]
            ax_im = fig.add_subplot(gs[2 * r, c])
            ax_tau = fig.add_subplot(gs[2 * r + 1, c], sharex=ax_im)
            img = panel(d, ages, half)
            ax_im.imshow(
                img,
                extent=[ages[0], ages[-1], extent_c[0], extent_c[1]],
                origin="lower",
                aspect="auto",
                interpolation="nearest",
            )
            ax_im.set_box_aspect(IMAGE_BOX_ASPECT)
            # Observed lifetime: catalogued camera detection, or the Sentinel-2
            # DryAdvection lifetime (sentinel_case).
            t_obs = float(d["lifetime"])
            ax_im.plot(t_obs, extent_c[1], marker="v", color="C3", ms=4, clip_on=False)
            ax_im.set_ylim(extent_c)
            ax_im.set_yticks([-0.5, 0, 0.5])
            # The contrail lies on the zero line, so drop the horizontal grid
            # here; the vertical (age) grid lines up with the sparkline.
            ax_im.grid(axis="y", visible=False)
            ax_im.tick_params(labelbottom=False)
            letter = f"({next(letters)})"
            if kind == "camera" and cam_title == "Ground-based cameras":
                letter += f" {CAMERAS[row['cam'][0]]['site']}"
            ax_im.set_title(letter, loc="left", fontsize="small")
            if r == 0:
                ax_im.set_title(name)
            if c == 0:
                ax_im.set_ylabel("Cross-track / km")

            m = model_tau(float(d["T"]), float(d["RHi"]), float(d["p"]))
            ax_tau.plot(m["time"], m["tau"], color="k", lw=0.8)
            _mark_t_subl(ax_tau, d, AGE_RANGE[1])
            ax_tau.axvline(t_obs, color="C3", lw=0.6)
            _mark_tau_at_obs(ax_tau, m, t_obs, AGE_RANGE[1], overlay=False)
            ax_tau.set_ylim(TAU_LIM)
            ax_tau.set_yticks([0, 2, 4, 6])
            ax_tau.set_xlim(ages[0], ages[-1])
            ax_tau.text(
                0.99,
                0.93,
                rf"{float(d['T']):.0f} K, RHi {100 * float(d['RHi']):.0f}\%",
                transform=ax_tau.transAxes,
                ha="right",
                va="top",
                fontsize="small",
            )
            if c == 0:
                ax_tau.set_ylabel(r"$\tau$")
            else:
                ax_tau.tick_params(labelleft=False)
            if r == len(rows) - 1:
                ax_tau.set_xlabel("Contrail age / s")
            else:
                ax_tau.tick_params(labelbottom=False)

    fig.legend(
        handles=[
            Line2D([], [], color="k", lw=0.8, label="Modelled optical thickness"),
            Line2D([], [], marker="^", ms=4.5, mfc="w", mec="k", mew=0.4, ls="none", label=r"Modelled $t_\mathrm{subl}$"),
            Line2D([], [], color="C3", lw=0.6, marker="v", ms=4, label="Observed end of contrail"),
            Line2D([], [], marker="o", ms=3.5, mfc="C3", mec="w", mew=0.5, ls="none", label=r"Modelled $\tau$ at observed end"),
        ],
        loc="outside lower center",
        ncols=4,
    )
    return fig


# %% ---------------------------------------------------- overlay variant
# Optical thickness drawn over the images, one full-width column, images at
# true aspect (the same km per cm along and across the trail).
OVERLAY_AGE_RANGE = (-2, 50)
OVERLAY_HALF_WIDTH_KM = 0.7
_HALO = [patheffects.withStroke(linewidth=1.3, foreground="k", alpha=0.7)]


def plot_overlay(rows=ROWS_COBALT, s2_lifetime="dry_advection"):
    ages = np.linspace(*OVERLAY_AGE_RANGE, 1400)  # ~0.03 s per sample
    span = np.ptp(OVERLAY_AGE_RANGE)
    half = OVERLAY_HALF_WIDTH_KM
    # A row is one lifetime band: one camera ("cam") or several ("cams"),
    # then its Sentinel-2 case.
    panels = []
    for row in rows:
        for cam in row.get("cams", [row.get("cam")]):
            site = CAMERAS[cam[0]]["site"]
            panels.append((f"{site} camera", prep_camera(*cam), camera_panel))
        panels.append(("Sentinel-2", sentinel_case(row["s2"], s2_lifetime), sentinel_panel))
    # True aspect: box height/width = cross-track km / along-track km. Rows
    # are sized to match, so every image spans the full width.
    aspects = [2 * half / (span * _speed_km_s(d)) for _, d, _ in panels]
    # Image boxes ~6.3 cm wide; add room for each title and for the axis
    # label and legend.
    height_cm = 6.3 * sum(aspects) + 0.5 * len(panels) + 1.9
    fig = plt.figure(figsize=(8.5 / 2.54, height_cm / 2.54))
    gs = fig.add_gridspec(len(panels), 1, height_ratios=aspects)
    n = len(panels)
    letters = iter("abcdefghijkl")
    axes = []
    for i, ((name, d, panel), aspect) in enumerate(zip(panels, aspects)):
        ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
        axes.append(ax)
        img = panel(d, ages, half)
        ax.imshow(
            img,
            extent=[ages[0], ages[-1], -half, half],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_box_aspect(aspect)
        ax.set_xlim(OVERLAY_AGE_RANGE)
        ax.set_ylim(-half, half)
        ax.set_yticks([-0.5, 0, 0.5])
        ax.grid(axis="y", visible=False)
        t_obs = float(d["lifetime"])
        ax.set_facecolor("0.8")  # where a camera strip ends: no data
        title = (
            rf"({next(letters)}) {name}: {float(d['T']):.0f} K, "
            rf"RHi {100 * float(d['RHi']):.0f}\%"
        )

        tw = ax.twinx()
        tw.set_box_aspect(aspect)
        m = model_tau(float(d["T"]), float(d["RHi"]), float(d["p"]))
        tw.plot(m["time"], m["tau"], color="w", lw=0.55, path_effects=_HALO)
        off_axis = _mark_t_subl(tw, d, OVERLAY_AGE_RANGE[1], label_inside=False)
        if off_axis:
            title += rf"; $t_\mathrm{{subl}}$ = {off_axis}"
        ax.set_title(title, loc="left", fontsize="small")
        _mark_tau_at_obs(tw, m, t_obs, OVERLAY_AGE_RANGE[1], overlay=True)
        # On the twin axes, which are drawn last, so the marker sits above
        # the top spine rather than under it.
        tw.plot(t_obs, TAU_LIM[1], marker="v", color="C3", ms=3.5, clip_on=False, zorder=8)
        tw.set_ylim(TAU_LIM)
        tw.set_yticks([0, 2, 4, 6])
        tw.grid(False)
        tw.set_ylabel(r"$\tau$", rotation=0, va="center", labelpad=8)
        if i < n - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Contrail age / s")
    fig.supylabel("Cross-track / km", fontsize="medium")

    fig.legend(
        handles=[
            Line2D([], [], color="w", lw=0.55, path_effects=_HALO, label="Modelled optical thickness"),
            Line2D([], [], marker="^", ms=3.5, mfc="w", mec="k", mew=0.4, ls="none", label=r"Modelled $t_\mathrm{subl}$"),
            Line2D([], [], color="C3", lw=0, marker="v", ms=3.5, label="Observed end of contrail"),
            Line2D([], [], marker="o", ms=3, mfc="C3", mec="w", mew=0.5, ls="none", label=r"Modelled $\tau$ at observed end"),
        ],
        loc="outside lower center",
        ncols=2,
    )
    return fig


if __name__ == "__main__":
    for suffix, rows in [("", ROWS), ("_cobalt", ROWS_COBALT)]:
        fig = plot(rows)
        fig.savefig(ROOT / f"paper/output/example_images{suffix}.pdf")
        fig.savefig(ROOT / f"paper/output/example_images{suffix}.png")
        plt.close(fig)
        fig = plot_overlay(rows)
        fig.savefig(ROOT / f"paper/output/example_images_overlay{suffix}.pdf")
        fig.savefig(ROOT / f"paper/output/example_images_overlay{suffix}.png")
        plt.close(fig)
    fig = plot_overlay(ROWS_INTERLEAVED)
    fig.savefig(ROOT / "paper/output/example_images_overlay_interleaved.pdf")
    fig.savefig(ROOT / "paper/output/example_images_overlay_interleaved.png")
    plt.close(fig)
