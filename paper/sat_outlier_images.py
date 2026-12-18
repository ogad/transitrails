"""Sentinel-2 images of the five constrained retrieval outliers flagged as
having a cloudy background (obs_inferred_rhi.CLOUDY_TRUNCATED).

Each image is a strip along the annotated contrail, resampled onto contrail
age exactly as in paper/example_images.py (distance behind the young end /
(ground speed - along-track IAGOS wind), the DryAdvection age), at true
aspect. The red marker is the annotated end: the DryAdvection lifetime. No
model or annotation polygon is drawn.

Rendering: the 8-bit true-colour product (TCI) clips at a reflectance of
~0.25, so cloud saturates. Instead the 12-bit 10 m bands B04, B03 and B02 are
converted to top-of-atmosphere reflectance (with the processing-baseline
offset from the scene metadata) and drawn with the Copernicus Browser's
default "True Color (optimized)" script (optimized_true_colour: highlight
compression up to a reflectance of 3, gamma 1.8, saturation 1.2, sRGB), so
bright cloud keeps its structure. Bands are downloaded into
example_images.S2_DIR if missing; strips are cached.
"""
import json
import re
import urllib.request
from pathlib import Path

import imagecodecs
from scipy.ndimage import map_coordinates
from shapely.geometry import shape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
HERE = HERE.resolve()
from paper import example_images as E
from paper.obs_inferred_rhi import CLOUDY_TRUNCATED

AGE_RANGE = (-3, 35)  # s; the annotated lifetimes are 10-14 s
HALF_WIDTH_KM = 1.0  # across the trail, enough to see the background
WIDTH_CM = 16.0


def _band_path(r, band):
    """Download one 10 m L1C band (e.g. "B04") for a catalogue row, if needed."""
    dest = E.S2_DIR / f"{r.scene_id}_{band}.jp2"
    if dest.exists():
        return dest
    prefix = r.base_url.replace("gs://gcp-public-data-sentinel-2/", "") + "/GRANULE/"
    api = "https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o"
    with urllib.request.urlopen(f"{api}?prefix={prefix}&fields=items(name)") as f:
        names = [it["name"] for it in json.load(f)["items"]]
    (name,) = [n for n in names if n.endswith(f"_{band}.jp2") and "IMG_DATA" in n]
    urllib.request.urlretrieve(f"https://storage.googleapis.com/gcp-public-data-sentinel-2/{name}", dest)
    return dest


def _strip_rows_cols(r, d, res=E.S2_RES):
    """Tile pixel coordinates (for a band of pixel size res, m) of the strip
    grid of example_images.prep_sentinel."""
    proj = E._utm(r.crs)
    geom = shape(json.loads(r.contrail_label))
    parts = getattr(geom, "geoms", [geom])
    X, Y = proj(*np.concatenate([np.asarray(g.exterior.coords) for g in parts]).T)
    p0 = np.array([r.x, r.y])
    far_i = np.hypot(X - p0[0], Y - p0[1]).argmax()
    u = np.array([X[far_i], Y[far_i]]) - p0
    u /= np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    S, C = np.meshgrid(d["s_m"], d["c_m"])
    gx = p0[0] + S * u[0] + C * n[0]
    gy = p0[1] + S * u[1] + C * n[1]
    xmin, xmax, ymin, ymax = json.loads(r.extent)
    return (ymax - gy) / res - 0.5, (gx - xmin) / res - 0.5


# Copernicus Browser default "True Color (optimized)" rendering, ported from
# custom-scripts.sentinel-hub.com/sentinel-2/l2a_optimized/script.js
# (CC BY-SA 4.0): highlight compression up to MAX_R, gamma, saturation, sRGB.
MAX_R, MID_R, SAT, GAMMA, G_OFF = 3.0, 0.13, 1.2, 1.8, 0.01


def _adj(a, tx=MID_R, ty=1.0, max_c=MAX_R):
    """Contrast enhancement with highlight compression (script.js `adj`)."""
    ar = np.clip(a / max_c, 0, 1)
    return ar * (ar * (tx / max_c + ty - 1) - ty) / (ar * (2 * tx / max_c - 1) - tx / max_c)


def _adj_gamma(b):
    off_pow = G_OFF**GAMMA
    return ((b + G_OFF) ** GAMMA - off_pow) / ((1 + G_OFF) ** GAMMA - off_pow)


def _srgb(c):
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.abs(c) ** 0.41666666666 - 0.055)


def optimized_true_colour(rgb):
    """(..., 3) TOA reflectance (B04, B03, B02) -> display RGB in [0, 1]."""
    lin = _adj_gamma(_adj(rgb))
    avg = lin.mean(axis=-1, keepdims=True) * (1 - SAT)
    return _srgb(np.clip(avg + lin * SAT, 0, 1))


def _radiometry(r):
    """(quantification value, per-band additive offset) from the product
    metadata. Processing baseline 04.00+ (from January 2022) adds -1000."""
    path = r.base_url.replace("gs://gcp-public-data-sentinel-2/", "")
    url = f"https://storage.googleapis.com/gcp-public-data-sentinel-2/{path}/MTD_MSIL1C.xml"
    with urllib.request.urlopen(url) as f:
        xml = f.read().decode()
    q = float(re.search(r"<QUANTIFICATION_VALUE[^>]*>([\d.]+)<", xml).group(1))
    offs = {int(b): float(v) for b, v in
            re.findall(r'<RADIO_ADD_OFFSET band_id="(\d+)">(-?[\d.]+)<', xml)}
    return q, offs


def reflectance_strip(i, r, d):
    """(cross, along, rgb) top-of-atmosphere reflectance along the strip."""
    cache = E.CACHE / f"sentinel_bands_{i}.npz"
    if cache.exists():
        return np.load(cache)["rgb"]
    rows, cols = _strip_rows_cols(r, d)
    q, offs = _radiometry(r)
    bands = []
    for b, band_id in (("B04", 3), ("B03", 2), ("B02", 1)):  # band_id as in the metadata
        tile = imagecodecs.jpeg2k_decode(_band_path(r, b).read_bytes()).astype(np.float32)
        dn = map_coordinates(tile, [rows, cols], order=1, cval=np.nan)
        del tile
        bands.append((dn + offs.get(band_id, 0.0)) / q)
    rgb = np.stack(bands, axis=-1).astype(np.float32)
    np.savez(cache, rgb=rgb)
    return rgb


def browser_panel(i, r, d, ages, half_km):
    rgb = reflectance_strip(i, r, d)[np.abs(d["c_m"]) <= half_km * 1000]
    return E._resample(optimized_true_colour(rgb), d["age_col"], ages)


CIRRUS_RES = 60.0  # m, B10 pixel size
CIRRUS_STRETCH = (1, 99.5)  # percentiles of each strip for the grey scale


def cirrus_strip(i, r, d):
    """(cross, along) B10 (1375 nm) TOA reflectance along the strip, nearest
    60 m pixel (no smoothing). Water vapour absorbs strongly at 1375 nm, so
    low cloud is dark and only high cloud, such as contrails, is bright: the
    band Woldhuis et al. used for contrails over white or noisy backgrounds."""
    cache = E.CACHE / f"sentinel_b10_{i}.npz"
    if cache.exists():
        return np.load(cache)["b10"]
    rows, cols = _strip_rows_cols(r, d, res=CIRRUS_RES)
    q, offs = _radiometry(r)
    tile = imagecodecs.jpeg2k_decode(_band_path(r, "B10").read_bytes()).astype(np.float32)
    dn = map_coordinates(tile, [rows, cols], order=0, cval=np.nan)
    b10 = ((dn + offs.get(10, 0.0)) / q).astype(np.float32)  # band_id 10 is B10
    np.savez(cache, b10=b10)
    return b10


def cirrus_panel(i, r, d, ages, half_km):
    b10 = cirrus_strip(i, r, d)[np.abs(d["c_m"]) <= half_km * 1000]
    return E._resample(b10[..., None], d["age_col"], ages)[..., 0]


def case_index(scene_id, icao24):
    cat = E._s2_catalogue()
    (i,) = cat.index[(cat.scene_id == scene_id) & (cat.icao24 == icao24)]
    return int(i)


def main(band="true_colour"):
    """band: "true_colour" (Copernicus Browser rendering) or "cirrus" (B10
    reflectance in grey, each strip with its own colour bar)."""
    cat = E._s2_catalogue()
    idx = sorted((case_index(*k) for k in CLOUDY_TRUNCATED),
                 key=lambda i: cat.sensing_time[i])
    ages = np.linspace(*AGE_RANGE, 1400)
    span = np.ptp(AGE_RANGE)
    cases = [E.sentinel_case(i) for i in idx]
    aspects = [2 * HALF_WIDTH_KM / (span * E._speed_km_s(d)) for d in cases]

    image_w_cm = WIDTH_CM - (1.6 if band == "true_colour" else 3.2)  # y axis (+ colour bars)
    height_cm = image_w_cm * sum(aspects) + 0.55 * len(cases) + 1.6
    fig = plt.figure(figsize=(WIDTH_CM / 2.54, height_cm / 2.54))
    gs = fig.add_gridspec(len(cases), 1, height_ratios=aspects)
    axes = []
    for k, (i, d, aspect) in enumerate(zip(idx, cases, aspects)):
        r = cat.loc[i]
        ax = fig.add_subplot(gs[k], sharex=axes[0] if axes else None)
        axes.append(ax)
        extent = [ages[0], ages[-1], -HALF_WIDTH_KM, HALF_WIDTH_KM]
        if band == "true_colour":
            ax.imshow(browser_panel(i, r, d, ages, HALF_WIDTH_KM), extent=extent,
                      origin="lower", aspect="auto", interpolation="nearest")
        else:
            img = cirrus_panel(i, r, d, ages, HALF_WIDTH_KM)
            lo, hi = np.nanpercentile(img, CIRRUS_STRETCH)
            im = ax.imshow(img, extent=extent, origin="lower", aspect="auto",
                           interpolation="nearest", cmap="Greys_r", vmin=lo, vmax=hi)
            cb = fig.colorbar(im, ax=ax, pad=0.02)
            cb.set_label("B10 reflectance", size="small")
            cb.ax.tick_params(labelsize="x-small")
        ax.set_box_aspect(aspect)
        ax.set_xlim(AGE_RANGE)
        ax.set_ylim(-HALF_WIDTH_KM, HALF_WIDTH_KM)
        ax.set_yticks([-1, 0, 1])
        # The contrail lies on the zero line: no horizontal grid over it.
        ax.grid(axis="y", visible=False)
        t_obs = float(d["lifetime"])
        ax.plot(t_obs, HALF_WIDTH_KM, marker="v", color="C3", ms=4, clip_on=False, zorder=8)
        when = pd.Timestamp(r.sensing_time).strftime("%Y-%m-%d %H:%M")
        ax.set_title(
            rf"({'abcde'[k]}) {when} UTC, {r.registration}: lifetime {t_obs:.1f} s, "
            rf"RHi {100 * r.rhi_iagos:.0f}\% (IAGOS), {100 * r.rhi_era5:.0f}\% (ERA5)",
            loc="left", fontsize="small")
        if k < len(cases) - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Contrail age / s")
    fig.supylabel("Cross-track / km", fontsize="medium")
    fig.legend(handles=[Line2D([], [], color="C3", lw=0, marker="v", ms=4,
                               label="Annotated end of contrail (DryAdvection lifetime)")],
               loc="outside lower center")
    return fig


if __name__ == "__main__":
    fig = main()
    fig.savefig(HERE / "output/fig_sat_outlier_images.pdf")
    plt.close(fig)
    fig = main("cirrus")
    fig.savefig(HERE / "output/fig_sat_outlier_images_cirrus.pdf")
