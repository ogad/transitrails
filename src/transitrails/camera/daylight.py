"""Sun elevation at the cameras, for restricting analyses to daylight.

The COBALT cameras record a fixed 06:00-18:00 UTC window with fixed exposure,
so in winter the first and last hours are dark: no COBALT image with the sun
below the horizon yields a detection, and detection rates only recover once
the sun is ~3 deg up. SIRTA's camera follows the daylight and adapts its
exposure, and still detects (sunlit) contrails in twilight. To compare the
sites over the same conditions, analyses keep only images taken with the sun
at least MIN_SUN_ELEVATION_DEG above the horizon at the camera.

Times are naive UTC throughout (image, detection and counterfactual times are
all UTC; checked against image brightness).
"""
from transitrails.paths import OUTPUT_DIR
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

MIN_SUN_ELEVATION_DEG = 3.0

# Analysis period, [start, end): 1 November 2024 to 31 October 2025 inclusive.
# (The COBALT transients run to 5 November 2025; those days are excluded.)
ANALYSIS_WINDOW = ("2024-11-01", "2025-11-01")

# (lat, lon) of the analysis cameras, from arguslib's cameras.yml.
CAMERA_POSITIONS = {
    "3-7": (51.146668, -1.439252),
    "5-1": (50.952369, -1.363346),
    "5-3": (51.320375, -1.443658),
    "5-4": (51.09967, -1.78568),
    "srf02-01": (48.713, 2.208),
}


def camera_positions():
    """{camera id: (lat, lon)} of the analysis cameras."""
    return CAMERA_POSITIONS


def sun_elevation(times, cameras):
    """Solar elevation (deg) at each camera and UTC time.

    Low-precision almanac formula, geometric (no atmospheric refraction, which
    adds ~0.2-0.5 deg near the horizon); ~0.1 deg, ample for a few-degree cut.
    `cameras` is a camera id or an array of ids, one per time.
    """
    times = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    pos = camera_positions()
    if isinstance(cameras, str):
        lat, lon = np.full(len(times), pos[cameras][0]), np.full(len(times), pos[cameras][1])
    else:
        cams = pd.Series(np.asarray(cameras))
        missing = set(cams.unique()) - set(pos)
        if missing:
            raise KeyError(f"No position for cameras {sorted(map(str, missing))}")
        lat = cams.map(lambda c: pos[c][0]).to_numpy(float)
        lon = cams.map(lambda c: pos[c][1]).to_numpy(float)

    n = times.to_julian_date().to_numpy() - 2451545.0
    mean_lon = (280.460 + 0.9856474 * n) % 360
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    ecl_lon = np.radians(mean_lon + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    obliq = np.radians(23.439 - 4e-7 * n)
    ra = np.arctan2(np.cos(obliq) * np.sin(ecl_lon), np.cos(ecl_lon))
    dec = np.arcsin(np.sin(obliq) * np.sin(ecl_lon))
    gmst_h = (18.697374558 + 24.06570982441908 * n) % 24
    hour_angle = np.radians(gmst_h * 15 + lon) - ra
    lat = np.radians(lat)
    return np.degrees(
        np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(hour_angle))
    )


def is_daylight(times, cameras, min_elevation=MIN_SUN_ELEVATION_DEG):
    """Boolean array: sun at least `min_elevation` deg up at the camera."""
    return sun_elevation(times, cameras) >= min_elevation


def in_analysis(times, cameras, min_elevation=MIN_SUN_ELEVATION_DEG, window=ANALYSIS_WINDOW):
    """Boolean array: inside the analysis period and in daylight at the camera.
    Apply to detections, detection attempts and the counterfactual alike, and
    count images with get_number_of_images(cam, MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)."""
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(times)))
    in_window = np.asarray((t >= pd.Timestamp(window[0])) & (t < pd.Timestamp(window[1])))
    return in_window & is_daylight(t, cameras, min_elevation)


def _detection_files(camera):
    """Monthly detection files for one camera, in OUTPUT_DIR."""
    pattern = "detections_sirta_*.nc" if camera == "srf02-01" else f"detections_cobalt_{camera}_*.nc"
    return sorted(glob.glob(str(OUTPUT_DIR / pattern)))


def image_times(camera):
    """UTC times of every transient image for one camera (see image_index)."""
    return pd.DatetimeIndex(image_index(camera)["time"])


def analysis_images(cameras):
    """(icao, time, camera) of every image in the analysis: inside
    ANALYSIS_WINDOW, in daylight, and after 3-7's dirty-optics period -- the
    same images get_number_of_images(cam, MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)
    counts."""
    ix = image_index(cameras)
    ix = ix[~((ix.camera == "3-7") & (ix.time <= pd.Timestamp(2025, 3, 7, 10, 20)))]
    return ix[in_analysis(ix.time, ix.camera)].reset_index(drop=True)


def image_index(cameras):
    """DataFrame (icao, time, camera) of every transient image for the given
    cameras.

    The detection files hold one entry per image the algorithm processed, which
    is every image in the camera archive (checked image by image for all five
    cameras), so this reads them rather than the archive.
    """
    rows = []
    for camera in [cameras] if isinstance(cameras, str) else cameras:
        for f in _detection_files(camera):
            with xr.open_dataset(f) as ds:
                rows.append(pd.DataFrame({
                    "icao": ds["icao"].values.astype(str),
                    "time": ds["time"].values,
                    "camera": camera,
                }))
    return pd.concat(rows, ignore_index=True)
