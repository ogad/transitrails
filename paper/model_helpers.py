"""Helpers shared by obs_model_comparison.py, sat_retrieval_cv.py and beta_eff_bias.py.

Moved verbatim from two exploratory scripts (camera_lifetime_skill.py and
analytical_comparison_diagnostics.py, kept in the archive/drafts-2026-12 tag),
so the manuscript scripts no longer import those whole files:

* load_cameras -- all ground-camera detections merged with their meteorology;
* ModelLookup  -- the numerical model's observable lifetime on (T, RHi), read
  off the lookup grid that jobs/rhi_t_beta_tau_lookup.py builds;
* dT_threshold -- plume excess temperature at which the contrail sublimates
  (lower crossing of the mixing line with ice saturation).
"""
from transitrails.paths import OUTPUT_DIR
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = OUTPUT_DIR

CAMERAS = [
    ("sirta", "SIRTA"),
    ("cobalt-3-7", "COBALT"),
    ("cobalt-5-1", "COBALT"),
    ("cobalt-5-3", "COBALT"),
    ("cobalt-5-4", "COBALT"),
]

BETA = 1.1           # dilution exponent of the lookup run compared with the cameras
TAU_M = 0.01
RHI_PERSIST = 1.0    # ambient ice saturation: above this the model is unbounded

LOOKUP = OUT / "t_rhi_beta_tau_lookup.pkl"

G = 1.64  # Pa/K, default mixing-line slope for dT_threshold (eta = 0.3 at 250 hPa)


# ======================================================= camera detections ==
def _paths(camera):
    if camera == "sirta":
        return (OUT / "measured_detections_sirta_xarray.pq",
                OUT / "detection_meteorology_sirta_xarray.pq")
    cam = camera.removeprefix("cobalt-")
    return (OUT / f"measured_detections_cobalt_{cam}_xarray.pq",
            OUT / f"detection_meteorology_cobalt_{cam}_xarray.pq")


def load_cameras():
    """One tidy frame; `camera` is the instrument, `source` the instrument class."""
    frames = []
    for camera, source in CAMERAS:
        det_path, met_path = _paths(camera)
        det = pd.read_parquet(det_path)
        met = pd.read_parquet(met_path)
        d = det.merge(met, on=["icao", "time"], how="left", suffixes=("", "_met"))
        d["camera"], d["source"] = camera, source
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
    df["p_i_sat"] = p_i_0_murphy_koop(df.t)
    df["rhi"] = df.p_wv / df.p_i_sat
    df["log_t_obs"] = np.log10(df.contrail_lifetime_s)

    ok = (df.contrail_lifetime_s.notna() & (df.contrail_lifetime_s > 0)
          & df.rhi.notna() & df.t.notna())
    n_bad = int((~ok).sum())
    df = df[ok].reset_index(drop=True)
    print(f"loaded {len(df)} detections across {df.camera.nunique()} cameras "
          f"({n_bad} dropped for a missing lifetime or missing meteorology)")
    return df



# ================================================== numerical model lookup ==
def model_grid(tau, beta=BETA, tau_m=TAU_M):
    """(T_a, RHi_a, lifetime) grid for one observability threshold, cached to npz."""
    cache = OUT / f"observable_lifetime_grid_tau{tau:.2f}_b{beta}_tm{tau_m}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["T_a"], z["RHi_a"], z["lt"]

    from transitrails.model.core.parameter_space import ModelledParameterSpace
    mps = ModelledParameterSpace.load(LOOKUP)
    da = mps.observable_lifetime(tau).sel(beta=beta, tau_m=tau_m).squeeze()
    da = da.transpose("T_a", "RHi_a")
    T_a, RHi_a, lt = da.T_a.values, da.RHi_a.values, da.values
    np.savez(cache, T_a=T_a, RHi_a=RHi_a, lt=lt)
    return T_a, RHi_a, lt


# the model's four possible statements at a given (T, RHi).  Keeping these
# distinct is the single most important change from the previous script, which
# mapped `zero`, `unbounded` and `no_coverage` all onto NaN and then dropped them.
FINITE, ZERO, UNBOUNDED, NO_COVERAGE = "finite", "zero", "unbounded", "no_coverage"


class ModelLookup:
    """log10 observable lifetime on (T, RHi), read correctly off the lookup grid.

    Three corrections to the reader in the previous script:

    * interpolation is in log10(t), not t.  A single T row of the grid spans 3 s
      to 189 s, and linear interpolation across that range biases every
      between-node value upwards -- at 215 K and RHi 0.975, between nodes at
      55.9 s and 189.1 s, the old reader returned 122.5 s against 102.9 s here.
      The bias is worst in the steep near-saturation region that sets the
      long-lifetime tail.
    * RHi > 1 is `+inf`, not 9999.99 s.  The grid encodes an unbounded lifetime as
      a ceiling value, which bilinear interpolation then smears across the
      1.00 -> 1.05 cell as though a contrail there lasted ~5000 s.  Ambient ice
      supersaturation means no sublimation at all, so the lifetime is not large,
      it is undefined, and it has to propagate as `inf`.
    * `lt == 0` is a prediction -- no observable contrail forms -- not a missing
      value.  It appears only at T >= 222 K (3 nodes at 222 K, 11 at 223 K, 17 at
      224 K), which is the Schmidt-Appleman edge.  A detection there is the model
      being wrong in the most falsifiable way it can be, and it must be counted,
      not discarded.

    T outside the grid returns NaN, meaning the model says nothing at all.  That
    is a fourth, distinct outcome and `classify` reports it separately.
    """

    def __init__(self, tau, beta=BETA, tau_m=TAU_M):
        self.tau, self.beta, self.tau_m = tau, beta, tau_m
        T_a, RHi_a, lt = model_grid(tau, beta, tau_m)

        keep = RHi_a <= RHI_PERSIST + 1e-9
        self.T_a, self.RHi_a = T_a, RHi_a[keep]
        sub = lt[:, keep]

        # interpolate log10(t) over the nodes that carry a lifetime, and carry the
        # zero-lifetime region as a separate indicator field so that a query near
        # the Schmidt-Appleman edge is reported as such rather than averaged with
        # its finite neighbours into a meaningless small number
        with np.errstate(divide="ignore", invalid="ignore"):
            log_lt = np.where(sub > 0, np.log10(np.where(sub > 0, sub, 1.0)), np.nan)
        self._f = RegularGridInterpolator((self.T_a, self.RHi_a), log_lt,
                                          bounds_error=False, fill_value=np.nan)
        self._zero = RegularGridInterpolator(
            (self.T_a, self.RHi_a), (sub <= 0).astype(float),
            bounds_error=False, fill_value=np.nan)

    def __call__(self, T, RHi):
        """log10 lifetime in dex; +inf if unbounded, NaN if the model is silent."""
        Tf, Rf = np.broadcast_arrays(np.asarray(T, float), np.asarray(RHi, float))
        pts = np.column_stack([Tf.ravel(), np.clip(Rf.ravel(), 0.0, RHI_PERSIST)])
        out = self._f(pts)
        # any query whose stencil touches a zero-lifetime node is inside the
        # no-contrail region as far as this grid can resolve it
        out = np.where(self._zero(pts) > 0, -np.inf, out)
        out = np.where(Rf.ravel() > RHI_PERSIST, np.inf, out)
        return out.reshape(Rf.shape)

    def classify(self, T, RHi):
        """Which of the model's four statements applies, as an object array."""
        v = self(T, RHi)
        return np.select([np.isnan(v), v == np.inf, v == -np.inf],
                         [NO_COVERAGE, UNBOUNDED, ZERO], default=FINITE)

    def covers_T(self, T):
        T = np.asarray(T, float)
        return (T >= self.T_a[0]) & (T <= self.T_a[-1])



# ============================================ analytical sublimation point ==
# dT search grid.  The mixing line crosses ice saturation twice; we want the LOWER
# root (the plume dilutes downwards in dT and becomes subsaturated there).  The
# lower root scales as ~(1 - RHi) * e_i / (G - de_i/dT), so it gets very small as
# RHi -> 1 and the grid has to reach well below 1e-3 K.
# the lower root scales as dT ~ (1 - RHi) * e_i(T) / G, so a draw a hair below
# saturation puts it many decades below 1 K; the floor has to be low enough that
# those still bracket rather than clamping at the first grid point.
_DT_GRID = np.logspace(-10, np.log10(120.0), 12000)


def dT_threshold(T, RHi, de=0.0, G=G):
    """Plume excess temperature at which excess vapour over ice falls to `de` (Pa).

    `de = 0` reproduces the complete-sublimation assumption of
    `analytical_comparison`.  `de > 0` is a crude stand-in for an optical-depth
    observability threshold: the contrail stops being detectable while it still
    holds some ice.  Vectorised over T and RHi.

    Returns NaN where the plume never becomes subsaturated, i.e. the ambient air
    is already at or above the threshold (RHi > 1 + de/e_i).  That is a physically
    meaningful outcome -- the contrail is persistent, not transient, and its
    lifetime is unbounded -- so it must be propagated as NaN rather than clipped
    to a large finite number.
    """
    T = np.atleast_1d(np.asarray(T, float))
    RHi = np.atleast_1d(np.asarray(RHi, float))
    G = np.asarray(G, float)
    excess = (
        RHi[:, None] * p_i_0_murphy_koop(T[:, None])
        + G[:, None] * _DT_GRID[None, :]  # doesn't currently work with a list of G.
        # + G[:, None] * _DT_GRID[None, :]  # doesn't currently work with a list of G.
        - p_i_0_murphy_koop(T[:, None] + _DT_GRID[None, :])
        - de
    )

    positive = excess > 0
    # already supersaturated as dT -> 0: no sublimation, unbounded lifetime
    persistent = (RHi * p_i_0_murphy_koop(T) - p_i_0_murphy_koop(T) - de) >= 0
    found = positive.any(axis=1) & ~persistent
    first = np.argmax(positive, axis=1)

    if np.any(found & (first == 0)):
        warnings.warn("dT root at the grid floor; lower the start of _DT_GRID.")

    # linear interpolation in log(dT) between the bracketing grid points
    rows = np.arange(len(T))
    lo, hi = np.maximum(first - 1, 0), first
    f_lo, f_hi = excess[rows, lo], excess[rows, hi]
    denom = f_hi - f_lo
    w = np.where(denom != 0, -f_lo / np.where(denom != 0, denom, 1.0), 0.0)
    log_dT = np.log10(_DT_GRID[lo]) + w * (
        np.log10(_DT_GRID[hi]) - np.log10(_DT_GRID[lo])
    )
    return np.where(found, 10**log_dT, np.nan)

