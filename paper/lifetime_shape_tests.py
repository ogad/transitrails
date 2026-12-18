"""
Is the Part 1 bi-exponential (paper/bi_exponential.py) a stable description of
the observed lifetimes, or is the distribution scale-free (power-law-like),
with the fitted timescales tracking the fit window?

1. Local e-folding time: one truncated exponential fitted by MLE in sliding
   windows of fixed log width (a factor of 2). A bi-exponential rises from
   ~t_short and levels off at t_long; a pure power law t^-alpha grows as
   t/alpha without limit; a power law (transients) plus an exponential
   (persistent) also levels off, but approaches the plateau more slowly.
   Fitted models are put through the same window estimator, so the curves are
   directly comparable with the data.
2. Window sensitivity: refit with t0 in 2-5 s (t_max at the Part 1 value) and
   t_max in 30-110 s (t0 = 3 s), per site and jointly. Stable timescales mean
   genuine scales; t_short growing with t0 and t_long with t_max means a
   heavy tail.
3. Model comparison on the Part 1 windows, per site: AIC (iid), a
   day-clustered Vuong test against the bi-exponential, and 10-fold
   cross-validation over days (5 fold assignments).
4. Day-block bootstrap of the joint fit: correlation of (t_long, f_long),
   and of the other parameter pairs.
5. Part 2 robustness: t_subl against RHi as classifiers of a target with no
   mixture model, observed lifetime > E, by ROC area (threshold-free) and
   Peirce skill (at the reference splits and the in-sample best threshold),
   paired within day-block replicates. As tsubl_mode_split.py: in-window
   detections, those failing the SAC at ERA5 dropped, ISSR -> t_subl = inf.

Computation is cached (paper/cache/lifetime_shape_tests.pkl); set RECOMPUTE
to rerun it. The figure is drawn from the cache.
"""
# %%
from transitrails.paths import OUTPUT_DIR
import os
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp

from paper.tsubl_heatmap import sublimation_time
from paper.bi_exponential import FIT_WINDOWS, P0_CANDIDATES
from transitrails.camera.daylight import in_analysis
from transitrails.day_bootstrap import DayBootstrap
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

ROOT = Path(__file__).parent.parent
OUT = OUTPUT_DIR
CACHE = ROOT / "paper/cache/lifetime_shape_tests.pkl"
FIG = ROOT / "paper/output/lifetime_shape_tests.pdf"
RECOMPUTE = not CACHE.exists()
QUICK = bool(os.environ.get("QUICK"))  # smoke test: few replicates, cache elsewhere

SITES = ["COBALT", "SIRTA"]
T0_SCAN = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
TMAX_SCAN = {"COBALT": [30.0, 35.0, 40.0, 45.0, 50.0, 55.0],
             "SIRTA": [30.0, 40.0, 50.0, 60.0, 80.0, 110.0]}
N_SCAN_BOOT = 200  # day-block replicates per scan window (diagnostic, not manuscript)
N_CV_FOLDS, N_CV_REPEATS = 10, 5
LOCAL_FLOOR = {"COBALT": 2.0, "SIRTA": 3.0}  # lowest edge of the local e-folding windows
EVENTS = [10.0, 15.0, 20.0, 30.0]  # s, model-free target: observed lifetime > E
T_CUT, ISSR = 30.0, 1.0
N_JOINT_BOOT = None  # all of DayBootstrap's (1000)
if QUICK:
    N_SCAN_BOOT, N_CV_REPEATS, N_JOINT_BOOT, RECOMPUTE = 5, 1, 20, True
    N_PB_QUICK = 10
    CACHE = Path(os.environ.get("TMPDIR", "/tmp")) / "lifetime_shape_tests_quick.pkl"


# %% Data
def load(det, met, camera):
    d = pd.read_parquet(OUT / det).merge(
        pd.read_parquet(OUT / met), on=["icao", "time"], how="left", suffixes=("", "_met")
    )
    d["camera"] = camera
    d = d[in_analysis(d.time, d.camera)].reset_index(drop=True)
    p_wv = d.pressure * d.q / (0.622 + (1 - 0.622) * d.q) * 100
    d["rhi"] = p_wv / p_i_0_murphy_koop(d.t)
    d["tsubl"] = sublimation_time(d.t.values, d.rhi.values, d.pressure.values * 100)
    return d


def load_all():
    cobalt = pd.concat(
        [load(f"measured_detections_cobalt_{c}_xarray.pq", f"detection_meteorology_cobalt_{c}_xarray.pq", c)
         for c in ["3-7", "5-1", "5-3", "5-4"]],
        ignore_index=True,
    )
    sirta = load("measured_detections_sirta_xarray.pq", "detection_meteorology_sirta_xarray.pq", "srf02-01")
    cobalt["site"], sirta["site"] = "COBALT", "SIRTA"
    df = pd.concat([cobalt, sirta], ignore_index=True)
    df = df[df.contrail_lifetime_s.notna()].reset_index(drop=True)
    df["tsubl_eff"] = df.tsubl.where(df.rhi < ISSR, np.inf)
    return df


# %% Distributions, each normalised over the window (a, b)
GL_X, GL_W = np.polynomial.legendre.leggauss(256)
LOG_GL_W = np.log(GL_W)


def log_z(logg, a, b):
    """log of the integral of exp(logg(t)) over (a, b), by Gauss-Legendre in log t."""
    la, lb = np.log(a), np.log(b)
    h = 0.5 * (lb - la)
    u = h * GL_X + 0.5 * (la + lb)
    return logsumexp(logg(np.exp(u)) + u + LOG_GL_W) + np.log(h)


def _e(x, lo=-4.0, hi=8.0):
    return np.exp(np.clip(x, lo, hi))


def lp_exp(t, tau, a, b):
    return -(t - a) / tau - np.log(tau) - np.log(-np.expm1(-(b - a) / tau))


def lp_shape(logg, t, a, b):
    return logg(t) - log_z(logg, a, b)


def g_pl(alpha):
    return lambda t: -alpha * np.log(t)


def g_plcut(alpha, tau):
    return lambda t: -alpha * np.log(t) - t / tau


def g_lognorm(mu, sigma):
    return lambda t: -0.5 * ((np.log(t) - mu) / sigma) ** 2 - np.log(t)


def g_weibull(k, lam):
    return lambda t: (k - 1) * np.log(t) - (t / lam) ** k


def lp_mix(z, lp1, lp2):
    """Mixture with window share expit(z) for component 2."""
    return np.logaddexp(log_expit(-z) + lp1, log_expit(z) + lp2)


MODELS = {
    "Exponential": dict(
        lp=lambda th, t, a, b: lp_exp(t, _e(th[0]), a, b),
        starts=[[np.log(8.0)], [np.log(20.0)]]),
    "Bi-exponential": dict(
        lp=lambda th, t, a, b: lp_mix(th[0], lp_exp(t, _e(th[1]), a, b), lp_exp(t, _e(th[2]), a, b)),
        starts=[[np.log((1 - f) / f), np.log(mA), np.log(mB)] for f, mA, mB in P0_CANDIDATES]),
    "Power law": dict(
        lp=lambda th, t, a, b: lp_shape(g_pl(th[0]), t, a, b),
        starts=[[1.0], [1.5], [2.0]]),
    "Power law, exp. cutoff": dict(
        lp=lambda th, t, a, b: lp_shape(g_plcut(th[0], _e(th[1])), t, a, b),
        starts=[[1.0, np.log(30.0)], [0.5, np.log(15.0)], [1.5, np.log(60.0)]]),
    "Lognormal": dict(
        lp=lambda th, t, a, b: lp_shape(g_lognorm(th[0], _e(th[1], -3, 3)), t, a, b),
        starts=[[1.5, np.log(1.0)], [0.5, np.log(1.5)], [2.5, np.log(0.7)]]),
    "Weibull": dict(
        lp=lambda th, t, a, b: lp_shape(g_weibull(_e(th[0], -3, 3), _e(th[1])), t, a, b),
        starts=[[np.log(0.7), np.log(8.0)], [np.log(1.0), np.log(10.0)], [np.log(0.5), np.log(4.0)]]),
    "Power law + exponential": dict(
        lp=lambda th, t, a, b: lp_mix(th[0], lp_shape(g_pl(th[1]), t, a, b), lp_exp(t, _e(th[2]), a, b)),
        starts=[[0.0, 2.0, np.log(25.0)], [-1.0, 1.5, np.log(20.0)], [1.0, 2.5, np.log(30.0)],
                [-2.0, 2.0, np.log(15.0)]]),
    "Lognormal + exponential": dict(
        lp=lambda th, t, a, b: lp_mix(th[0], lp_shape(g_lognorm(th[1], _e(th[2], -3, 3)), t, a, b),
                                      lp_exp(t, _e(th[3]), a, b)),
        starts=[[0.0, 1.0, np.log(1.0), np.log(25.0)], [-1.0, 1.5, np.log(0.7), np.log(20.0)],
                [1.0, 0.5, np.log(1.5), np.log(30.0)]]),
    # The hypothesis as posed: power-law transients, exponential persistent mode.
    # Fitted freely, the mixture above puts the exponential on the short end, so
    # here the exponential is held to the long end (tau > TAU_LONG_MIN).
    "Power-law transients + exp. long": dict(
        lp=lambda th, t, a, b: lp_mix(th[0], lp_shape(g_pl(th[1]), t, a, b),
                                      lp_exp(t, TAU_LONG_MIN + _e(th[2]), a, b)),
        starts=[[0.0, 2.0, np.log(15.0)], [-1.0, 3.0, np.log(10.0)], [1.0, 1.5, np.log(20.0)],
                [0.0, 4.0, np.log(5.0)]]),
}
N_PAR = {name: len(m["starts"][0]) for name, m in MODELS.items()}


TAU_LONG_MIN = 10.0  # s


def fit_model(name, t, w, a, b, starts=None):
    """Weighted MLE; returns (theta, nll)."""
    lp = MODELS[name]["lp"]

    def nll(th):
        v = -(w @ lp(th, t, a, b))
        return v if np.isfinite(v) else 1e300

    best = None
    for s in (MODELS[name]["starts"] if starts is None else starts):
        r = minimize(nll, np.asarray(s, float), method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def biexp_readable(th, a, b):
    """(t_short, t_long, f_long), f_long as the long share of contrails with t > a (as Part 1)."""
    z, ts, tl = th[0], _e(th[1]), _e(th[2])
    if ts > tl:
        z, ts, tl = -z, tl, ts
    g = expit(z)  # window share of the long component
    mA, mB = -np.expm1(-(b - a) / ts), -np.expm1(-(b - a) / tl)
    return ts, tl, (g / mB) / (g / mB + (1 - g) / mA)


def readable(name, th, a, b):
    if name == "Bi-exponential":
        return dict(zip(("t_short", "t_long", "f_long"), biexp_readable(th, a, b)))
    if name == "Power law + exponential":
        return dict(exp_window_share=expit(th[0]), alpha=th[1], tau=_e(th[2]))
    if name == "Power-law transients + exp. long":
        g, alpha, tau = expit(th[0]), th[1], TAU_LONG_MIN + _e(th[2])
        m_exp = -np.expm1(-(b - a) / tau)
        m_pl = 1 - (b / a) ** (1 - alpha) if alpha > 1 else np.nan  # window share of the PL above a
        return dict(exp_window_share=g, alpha=alpha, tau=tau,
                    f_long=(g / m_exp) / (g / m_exp + (1 - g) / m_pl))
    if name == "Power law, exp. cutoff":
        return dict(alpha=th[0], tau=_e(th[1]))
    if name == "Power law":
        return dict(alpha=th[0])
    if name == "Lognormal":
        return dict(mu=th[0], sigma=_e(th[1], -3, 3), median=np.exp(th[0]))
    if name == "Weibull":
        return dict(weibull_k=_e(th[0], -3, 3), lam=_e(th[1]))
    if name == "Exponential":
        return dict(tau=_e(th[0]))
    if name == "Lognormal + exponential":
        return dict(exp_window_share=expit(th[0]), median=np.exp(th[1]), sigma=_e(th[2], -3, 3), tau=_e(th[3]))


# Joint bi-exponential: timescales shared, a long share per site
def joint_nll(th, data):
    ts, tl = _e(th[-2]), _e(th[-1])
    v = 0.0
    for z, (t, w, a, b) in zip(th[:-2], data):
        v -= w @ lp_mix(z, lp_exp(t, ts, a, b), lp_exp(t, tl, a, b))
    return v if np.isfinite(v) else 1e300


def fit_joint_w(data, starts):
    best = None
    for s in starts:
        r = minimize(joint_nll, np.asarray(s, float), args=(data,), method="BFGS")
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def joint_readable(th, data):
    out = {}
    for s, z, (_, _, a, b) in zip(SITES, th[:-2], data):
        ts, tl, fl = biexp_readable(np.r_[z, th[-2:]], a, b)
        out[f"f_long_{s}"] = fl
    out["t_short"], out["t_long"] = ts, tl
    return out


JOINT_STARTS = [[np.log((1 - f) / f)] * 2 + [np.log(mA), np.log(mB)] for f, mA, mB in P0_CANDIDATES]


# %% Local e-folding time in sliding windows
def mean_excess(lam, s):
    """Mean of t - lo for an exponential with rate lam truncated to (lo, lo + s)."""
    x = lam * s
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    full = s * (1 / xs - 1 / np.expm1(xs))
    return np.where(small, s / 2 - lam * s**2 / 12, full)


def rate_from_mean(m, s, lo=-3.0, hi=5.0, n_iter=60):
    """Invert mean_excess (decreasing in lam) by bisection, vectorised."""
    m = np.asarray(m, float)
    a, b = np.full(m.shape, lo), np.full(m.shape, hi)
    for _ in range(n_iter):
        c = 0.5 * (a + b)
        go_up = mean_excess(c, s) > m
        a, b = np.where(go_up, c, a), np.where(go_up, b, c)
    return 0.5 * (a + b)


def local_windows(floor, top, ratio=2.0, step=2**0.25):
    lo, out = floor, []
    while lo * ratio <= top * 1.0001:
        out.append((lo, lo * ratio))
        lo *= step
    if out[-1][1] < top:
        out.append((top / ratio, top))
    return out


def model_mean_excess(name, th, a, b, lo, hi):
    """Mean of t - lo under a model fitted on (a, b), restricted to (lo, hi), by quadrature."""
    x = 0.5 * (hi - lo) * GL_X + 0.5 * (hi + lo)
    p = np.exp(MODELS[name]["lp"](th, x, a, b))
    return np.sum(GL_W * p * (x - lo)) / np.sum(GL_W * p)


# %% Classification of a model-free target
def roc_scores(x, y, Wm):
    """ROC area and Peirce skill, per replicate, for 'positive if x >= threshold'.

    x scores (inf allowed), y bool target, Wm (B+1, n) weights. Returns AUC (B+1,),
    the PSS at every unique threshold (B+1, K) and the thresholds (K,).
    """
    vals, inv = np.unique(x, return_inverse=True)
    K = len(vals)
    P = np.zeros((Wm.shape[0], K))
    N = np.zeros((Wm.shape[0], K))
    np.add.at(P.T, inv[y], Wm[:, y].T)
    np.add.at(N.T, inv[~y], Wm[:, ~y].T)
    Wp, Wn = P.sum(1, keepdims=True), N.sum(1, keepdims=True)
    N_below = np.cumsum(N, 1) - N
    auc = (P * (N_below + 0.5 * N)).sum(1) / (Wp[:, 0] * Wn[:, 0])
    H = np.cumsum(P[:, ::-1], 1)[:, ::-1] / Wp  # share of positives with x >= vals[k]
    F = np.cumsum(N[:, ::-1], 1)[:, ::-1] / Wn
    return auc, H - F, vals


# %% Compute
def compute():
    t_start = time.time()
    df = load_all()
    bs = DayBootstrap(df.time)
    out = dict(n_days=bs.n_days)

    site_t, site_days = {}, {}
    for s in SITES:
        m = df.site == s
        site_t[s] = df.contrail_lifetime_s.values[m]
        site_days[s] = bs.day_index(df.time[m])

    def W_of(s, mask):
        return bs.W[:, site_days[s][mask]]

    # 3. Model comparison on the Part 1 windows
    comp, fitted = [], {}
    for s in SITES:
        a, b = FIT_WINDOWS[s]
        inw = (site_t[s] > a) & (site_t[s] < b)
        t, days = site_t[s][inw], site_days[s][inw]
        w1 = np.ones(len(t))
        ll_day = {}
        for name in MODELS:
            th, nll = fit_model(name, t, w1, a, b)
            fitted[(s, name)] = th
            lp_i = MODELS[name]["lp"](th, t, a, b)
            ll_day[name] = np.bincount(days, weights=lp_i, minlength=bs.n_days)
            comp.append(dict(site=s, model=name, n_par=N_PAR[name], n=len(t), nll=nll,
                             aic=2 * N_PAR[name] + 2 * nll, **readable(name, th, a, b)))
        # Day-clustered Vuong: total log-lik difference vs the bi-exponential, resampling days
        for row in comp:
            if row["site"] != s:
                continue
            d = bs.W @ (ll_day[row["model"]] - ll_day["Bi-exponential"])
            row["dll_vs_biexp"] = d[0]
            row["dll_lo"], row["dll_hi"] = np.percentile(d[1:], [2.5, 97.5])
        # Cross-validation over days
        u_days = np.unique(days)
        cv = {name: [] for name in MODELS}
        for r in range(N_CV_REPEATS):
            fold_of_day = dict(zip(np.random.default_rng(100 + r).permutation(u_days),
                                   np.arange(len(u_days)) % N_CV_FOLDS))
            fold = np.array([fold_of_day[x] for x in days])
            for name in MODELS:
                tot = 0.0
                for k in range(N_CV_FOLDS):
                    test = fold == k
                    th, _ = fit_model(name, t, (~test).astype(float), a, b,
                                      starts=[fitted[(s, name)]] + MODELS[name]["starts"][:1])
                    tot += MODELS[name]["lp"](th, t[test], a, b).sum()
                cv[name].append(tot)
        for row in comp:
            if row["site"] == s:
                v = np.array(cv[row["model"]]) - np.array(cv["Bi-exponential"])
                row["cv_dll_vs_biexp"], row["cv_dll_min"], row["cv_dll_max"] = v.mean(), v.min(), v.max()
        print(f"model comparison done: {s} ({time.time() - t_start:.0f} s)")
    out["comparison"] = pd.DataFrame(comp)
    out["fitted"] = fitted

    # 2. Window sensitivity, per site (bi-exponential with bootstrap; other models point only)
    scan = []
    for s in SITES:
        a0, b0 = FIT_WINDOWS[s]
        windows = [(a, b0, "t0") for a in T0_SCAN] + [(a0, b, "tmax") for b in TMAX_SCAN[s]]
        for a, b, kind in windows:
            inw = (site_t[s] > a) & (site_t[s] < b)
            t, Wm = site_t[s][inw], W_of(s, inw)
            th0, _ = fit_model("Bi-exponential", t, Wm[0], a, b)
            reps = [biexp_readable(th0, a, b)]
            for k in range(1, N_SCAN_BOOT + 1):
                th, _ = fit_model("Bi-exponential", t, Wm[k], a, b,
                                  starts=[th0] + MODELS["Bi-exponential"]["starts"][:2])
                reps.append(biexp_readable(th, a, b))
            reps = np.array(reps)
            row = dict(site=s, kind=kind, t0=a, tmax=b, n=len(t))
            for j, key in enumerate(("t_short", "t_long", "f_long")):
                row[key] = reps[0, j]
                row[f"{key}_lo"], row[f"{key}_hi"] = np.percentile(reps[1:, j], [2.5, 97.5])
            for name in ("Power law + exponential", "Power-law transients + exp. long",
                         "Power law, exp. cutoff", "Lognormal"):
                th, _ = fit_model(name, t, Wm[0], a, b)
                row.update({f"{name}|{k_}": v for k_, v in readable(name, th, a, b).items()})
            scan.append(row)
        print(f"window scan done: {s} ({time.time() - t_start:.0f} s)")
    out["scan"] = pd.DataFrame(scan)

    # Joint scan (point estimates): t0 common to both sites; t_max for SIRTA, COBALT capped at 50 s
    jscan = []
    for kind, values in (("t0", T0_SCAN), ("tmax", TMAX_SCAN["SIRTA"])):
        for v in values:
            win = {s: ((v, FIT_WINDOWS[s][1]) if kind == "t0" else (FIT_WINDOWS[s][0], min(v, FIT_WINDOWS[s][1])))
                   for s in SITES}
            data = []
            for s in SITES:
                a, b = win[s]
                inw = (site_t[s] > a) & (site_t[s] < b)
                data.append((site_t[s][inw], np.ones(inw.sum()), a, b))
            th, _ = fit_joint_w(data, JOINT_STARTS)
            jscan.append(dict(kind=kind, value=v, **joint_readable(th, data)))
    out["joint_scan"] = pd.DataFrame(jscan)
    print(f"joint scan done ({time.time() - t_start:.0f} s)")

    # 4. Joint fit on the Part 1 windows, full day-block bootstrap
    masks = {s: (site_t[s] > FIT_WINDOWS[s][0]) & (site_t[s] < FIT_WINDOWS[s][1]) for s in SITES}

    def joint_data(k):
        return [(site_t[s][masks[s]], W_of(s, masks[s])[k], *FIT_WINDOWS[s]) for s in SITES]

    th0, _ = fit_joint_w(joint_data(0), JOINT_STARTS)
    jb = [joint_readable(th0, joint_data(0))]
    for k in range(1, (N_JOINT_BOOT or bs.W.shape[0] - 1) + 1):
        th, _ = fit_joint_w(joint_data(k), [th0] + JOINT_STARTS[:2])
        jb.append(joint_readable(th, joint_data(k)))
    out["joint_boot"] = pd.DataFrame(jb)
    print(f"joint bootstrap done ({time.time() - t_start:.0f} s)")

    # 1. Local e-folding time
    local = []
    for s in SITES:
        a_fit, b_fit = FIT_WINDOWS[s]
        for lo, hi in local_windows(LOCAL_FLOOR[s], b_fit):
            inw = (site_t[s] > lo) & (site_t[s] < hi)
            Wm = W_of(s, inw)
            m = (Wm * (site_t[s][inw] - lo)).sum(1) / Wm.sum(1)
            lam = rate_from_mean(m, hi - lo)
            row = dict(site=s, lo=lo, hi=hi, n=inw.sum(), t_mid=np.sqrt(lo * hi),
                       rate=lam[0], rate_lo=np.percentile(lam[1:], 2.5), rate_hi=np.percentile(lam[1:], 97.5))
            for name in ("Bi-exponential", "Power law + exponential", "Power-law transients + exp. long",
                         "Power law, exp. cutoff", "Power law", "Lognormal"):
                me = model_mean_excess(name, fitted[(s, name)], a_fit, b_fit, lo, hi)
                row[f"model|{name}"] = float(rate_from_mean(me, hi - lo))
            local.append(row)
    out["local"] = pd.DataFrame(local)

    # 5. Classification of observed lifetime > E by t_subl and by RHi
    cls = []
    for s in SITES:
        a, b = FIT_WINDOWS[s]
        m = (df.site == s).values & (df.contrail_lifetime_s > a).values & (df.contrail_lifetime_s < b).values \
            & df.tsubl_eff.notna().values
        t = df.contrail_lifetime_s.values[m]
        Wm = bs.W[:, bs.day_index(df.time[m])]
        for E in EVENTS:
            y = t > E
            res = {}
            for pred, col, ref in (("tsubl", "tsubl_eff", T_CUT), ("rhi", "rhi", ISSR)):
                x = df[col].values[m]
                auc, pss, vals = roc_scores(x, y, Wm)
                k_ref = int(np.searchsorted(vals, ref))
                k_best = int(np.argmax(pss[0]))
                res[pred] = dict(auc=auc, pss_ref=pss[:, k_ref], pss_best=pss[:, k_best],
                                 pss_max=pss.max(1), best=vals[k_best])
            row = dict(site=s, event=E, n=m.sum(), event_share=Wm[0, y].sum() / Wm[0].sum())
            for pred in res:
                for key in ("auc", "pss_ref", "pss_best"):
                    row[f"{pred}_{key}"] = res[pred][key][0]
                    row[f"{pred}_{key}_lo"], row[f"{pred}_{key}_hi"] = np.percentile(res[pred][key][1:], [2.5, 97.5])
                row[f"{pred}_best"] = res[pred]["best"]
            for key in ("auc", "pss_ref", "pss_max"):
                dlt = res["tsubl"][key] - res["rhi"][key]
                row[f"diff_{key}"] = dlt[0]
                row[f"diff_{key}_lo"], row[f"diff_{key}_hi"] = np.percentile(dlt[1:], [2.5, 97.5])
                row[f"diff_{key}_p_le0"] = np.mean(dlt[1:] <= 0)
            cls.append(row)
    out["classification"] = pd.DataFrame(cls)
    print(f"all done ({time.time() - t_start:.0f} s)")
    return out


if RECOMPUTE:
    res = compute()
    CACHE.write_bytes(pickle.dumps(res))
else:
    res = pickle.loads(CACHE.read_bytes())


# %% 6. Evidence for Part 1 that the bi-exponential is not a fit artefact
# Everything on the Part 1 windows, with the Part 1 joint fit (shared
# timescales, a long share per site). Model comparisons at the level of the
# joint fit: joint bi-exponential (4 parameters) against each single-component
# form fitted per site (2 x its parameters). Information criteria are iid; the
# day-clustered intervals resample days (DayBootstrap) at the fitted parameters.
N_PB = N_PB_QUICK if QUICK else 500  # parametric-bootstrap replicates of the LR, bi-exponential vs exponential
SINGLE = {"Exponential": "Exponential", "Lognormal": "Lognormal", "Weibull": "Weibull",
          "Gamma": "Power law, exp. cutoff"}  # gamma's t^(k-1) e^(-t/theta) is the PL-cutoff form, alpha = 1 - k


def window_long_share(a_c, b_c, Wm, n_iter=60):
    """MLE of the long component's share of in-window detections, per replicate (concave; Newton)."""
    g = np.full(Wm.shape[0], 0.5)
    diff = b_c - a_c
    for _ in range(n_iter):
        r = diff / ((1 - g[:, None]) * a_c + g[:, None] * b_c)
        g = np.clip(g + (Wm * r).sum(1) / np.maximum((Wm * r**2).sum(1), 1e-300), 1e-9, 1 - 1e-9)
    return g


def compute_evidence():
    t_start = time.time()
    df = load_all()
    bs = DayBootstrap(df.time)
    ev = {}
    site = {}
    for s in SITES:
        a, b = FIT_WINDOWS[s]
        m = (df.site == s).values & (df.contrail_lifetime_s > a).values & (df.contrail_lifetime_s < b).values
        site[s] = dict(t=df.contrail_lifetime_s.values[m], day=bs.day_index(df.time[m]),
                       rhi=df.rhi.values[m], a=a, b=b)
    data = [(site[s]["t"], np.ones(len(site[s]["t"])), site[s]["a"], site[s]["b"]) for s in SITES]
    th_j, nll_j = fit_joint_w(data, JOINT_STARTS)
    ts, tl = _e(th_j[-2]), _e(th_j[-1])
    ev["joint"] = joint_readable(th_j, data)
    n_tot = sum(len(site[s]["t"]) for s in SITES)

    # Per-detection log-likelihoods, summed by day, for each model
    def ll_day(lp_i, s):
        return np.bincount(site[s]["day"], weights=lp_i, minlength=bs.n_days)

    lld = {"Joint bi-exponential": sum(
        ll_day(lp_mix(z, lp_exp(site[s]["t"], ts, site[s]["a"], site[s]["b"]),
                      lp_exp(site[s]["t"], tl, site[s]["a"], site[s]["b"])), s)
        for z, s in zip(th_j[:-2], SITES))}
    nll = {"Joint bi-exponential": nll_j}
    k_par = {"Joint bi-exponential": 4}
    for label, name in [("Separate bi-exponentials", "Bi-exponential")] + list(SINGLE.items()):
        tot, tot_nll = 0.0, 0.0
        for s in SITES:
            th = res["fitted"][(s, name)]
            lp_i = MODELS[name]["lp"](th, site[s]["t"], site[s]["a"], site[s]["b"])
            tot = tot + ll_day(lp_i, s)
            tot_nll -= lp_i.sum()
        lld[label], nll[label], k_par[label] = tot, tot_nll, 2 * N_PAR[name]
    rows = []
    for label in lld:
        d = bs.W @ (lld["Joint bi-exponential"] - lld[label])  # positive: joint bi-exponential better
        rows.append(dict(model=label, k=k_par[label], nll=nll[label],
                         d_aic=2 * (k_par[label] - 4) + 2 * (nll[label] - nll_j),
                         d_bic=np.log(n_tot) * (k_par[label] - 4) + 2 * (nll[label] - nll_j),
                         dll=d[0], dll_lo=np.percentile(d[1:], 2.5), dll_hi=np.percentile(d[1:], 97.5),
                         dll_p_le0=np.mean(d[1:] <= 0)))
    ev["models"] = pd.DataFrame(rows)  # d_aic, d_bic: model minus joint bi-exponential (> 0: bi-exp. preferred)
    ev["n"] = {s: len(site[s]["t"]) for s in SITES}
    ev["n_days"] = {s: len(np.unique(site[s]["day"])) for s in SITES}

    # Parametric bootstrap of the LR, joint bi-exponential vs an exponential per site
    # (the mixture's null puts f_long on its boundary, so chi^2 does not apply)
    lr_obs = 2 * (nll["Exponential"] - nll_j)
    rng = np.random.default_rng(0)
    tau0 = {s: _e(res["fitted"][(s, "Exponential")][0]) for s in SITES}
    lr_null = []
    for k in range(N_PB):
        sim, nll0 = [], 0.0
        for s in SITES:
            a, b, n = site[s]["a"], site[s]["b"], len(site[s]["t"])
            u = rng.random(n)
            t_sim = a - tau0[s] * np.log1p(-u * -np.expm1(-(b - a) / tau0[s]))
            sim.append((t_sim, np.ones(n), a, b))
            nll0 += fit_model("Exponential", t_sim, np.ones(n), a, b, starts=[[np.log(tau0[s])]])[1]
        nll1 = fit_joint_w(sim, [th_j] + JOINT_STARTS[:2])[1]
        lr_null.append(2 * (nll0 - min(nll1, nll0)))
    ev["lr_obs"], ev["lr_null"] = lr_obs, np.array(lr_null)
    print(f"parametric bootstrap done ({time.time() - t_start:.0f} s)")

    # Shared vs separate timescales (nested, interior: chi^2 with 2 dof applies)
    ev["lr_shared"] = 2 * (nll_j - nll["Separate bi-exponentials"])

    # ISSR (ERA5 RHi > 100 %): long share with the timescales pinned to the joint
    # fit, for ISSR and for the rest; and a free single exponential for ISSR
    issr_rows = []
    for s in SITES:
        a, b = site[s]["a"], site[s]["b"]
        mA, mB = -np.expm1(-(b - a) / ts), -np.expm1(-(b - a) / tl)
        for subset, sel in (("ISSR", site[s]["rhi"] > 1.0), ("Not ISSR", site[s]["rhi"] <= 1.0),
                            ("All", np.ones(len(site[s]["t"]), bool))):
            t = site[s]["t"][sel]
            Wm = bs.W[:, site[s]["day"][sel]]
            a_c, b_c = np.exp(lp_exp(t, ts, a, b)), np.exp(lp_exp(t, tl, a, b))
            g = window_long_share(a_c, b_c, Wm)
            f_long = (g / mB) / (g / mB + (1 - g) / mA)
            row = dict(site=s, subset=subset, n=sel.sum(), f_long=f_long[0],
                       f_long_lo=np.percentile(f_long[1:], 2.5), f_long_hi=np.percentile(f_long[1:], 97.5))
            if subset == "ISSR":
                # Free fits on the ISSR subset alone: one exponential, and a bi-exponential
                th1, nll1 = fit_model("Exponential", t, np.ones(len(t)), a, b)
                th2, nll2 = fit_model("Bi-exponential", t, np.ones(len(t)), a, b)
                taus = [_e(fit_model("Exponential", t, Wm[k], a, b, starts=[th1])[0][0])
                        for k in range(1, Wm.shape[0])]
                row.update(tau_single=_e(th1[0]), tau_single_lo=np.percentile(taus, 2.5),
                           tau_single_hi=np.percentile(taus, 97.5), lr_biexp_vs_exp=2 * (nll1 - min(nll2, nll1)),
                           **{f"free_{k_}": v for k_, v in readable("Bi-exponential", th2, a, b).items()})
            issr_rows.append(row)
    ev["issr"] = pd.DataFrame(issr_rows)

    # Model-free: share in ISSR of all daylight detections above / below 30 s (as Part 1 L545),
    # pooled and per site, with day-block intervals
    split = []
    for label, sel in (("Both", np.ones(len(df), bool)), ("COBALT", (df.site == "COBALT").values),
                       ("SIRTA", (df.site == "SIRTA").values)):
        lt, issr = df.contrail_lifetime_s.values, (df.rhi > 1.0).values
        out = dict(sites=label)
        for side, m in (("below", sel & (lt < 30)), ("above", sel & (lt >= 30))):
            k_ = bs.total(df.time[m & issr]) if (m & issr).any() else np.zeros(bs.W.shape[0])
            n_ = bs.total(df.time[m])
            v = k_ / n_
            out[side], out[f"{side}_lo"], out[f"{side}_hi"] = v[0], *np.percentile(v[1:], [2.5, 97.5])
            out[f"n_{side}"] = m.sum()
        split.append(out)
    ev["issr_split"] = pd.DataFrame(split)
    print(f"evidence done ({time.time() - t_start:.0f} s)")
    return ev


if "evidence" not in res or RECOMPUTE:
    res["evidence"] = compute_evidence()
    CACHE.write_bytes(pickle.dumps(res))



# Per site: the site's bi-exponential (separate fit, 3 parameters) against each
# single-component form, at the fitted parameters. p_day: share of day-block
# replicates where the bi-exponential's log-lik advantage is <= 0 (raw) or <= its
# extra parameters (AIC-penalised); p_iid: Vuong's normal test on per-detection
# differences, ignoring same-day correlation, for comparison.
def compute_by_site():
    from scipy.stats import norm
    df = load_all()
    bs = DayBootstrap(df.time)
    rows = []
    for s in SITES:
        a, b = FIT_WINDOWS[s]
        m = (df.site == s).values & (df.contrail_lifetime_s > a).values & (df.contrail_lifetime_s < b).values
        t, day = df.contrail_lifetime_s.values[m], bs.day_index(df.time[m])
        lp = {name: MODELS[name]["lp"](res["fitted"][(s, name)], t, a, b)
              for name in ["Bi-exponential"] + list(SINGLE.values())}
        for label, name in SINGLE.items():
            d_i = lp["Bi-exponential"] - lp[name]
            dk = N_PAR["Bi-exponential"] - N_PAR[name]
            d = bs.W @ np.bincount(day, weights=d_i, minlength=bs.n_days)
            rows.append(dict(site=s, model=label, n=len(t), dk=dk, dll=d[0],
                             dll_lo=np.percentile(d[1:], 2.5), dll_hi=np.percentile(d[1:], 97.5),
                             d_aic=2 * (d[0] - dk), d_bic=2 * d[0] - dk * np.log(len(t)),
                             p_day=np.mean(d[1:] <= 0), p_day_pen=np.mean(d[1:] <= dk),
                             p_iid=norm.sf((d_i.sum() - dk) / (np.sqrt(len(t)) * d_i.std()))))
    return pd.DataFrame(rows)


if "by_site" not in res or RECOMPUTE:
    res["by_site"] = compute_by_site()
    CACHE.write_bytes(pickle.dumps(res))
print("\n6b. Per site: bi-exponential vs single-component forms (dAIC, dBIC > 0 favour the bi-exponential)")
for _, r in res["by_site"].iterrows():
    print(f"    {r.site:6s} {r.model:12s} dAIC {r.d_aic:+7.1f}  dBIC {r.d_bic:+7.1f}  dll {r.dll:+6.1f}"
          f" [{r.dll_lo:+6.1f}, {r.dll_hi:+6.1f}]  p_day {r.p_day:.3f}  p_day (AIC-penalised) {r.p_day_pen:.3f}"
          f"  p_iid {r.p_iid:.2g}")

ev = res["evidence"]
print("\n6. Evidence for Part 1 (Part 1 windows; joint fit "
      + ", ".join(f"{k} {v:.3g}" for k, v in ev["joint"].items()) + ")")
print(f"  n = {ev['n']}, days = {ev['n_days']}")
print("  Against the joint bi-exponential (d_aic, d_bic > 0 favour it; dll = its log-lik advantage, "
      "95 % day-block interval, p = share of day replicates <= 0):")
for _, r in ev["models"].iterrows():
    print(f"    {r.model:26s} k={r.k}  dAIC {r.d_aic:+8.1f}  dBIC {r.d_bic:+8.1f}"
          f"  dll {r.dll:+7.1f} [{r.dll_lo:+6.1f}, {r.dll_hi:+6.1f}] p={r.dll_p_le0:.3f}")
from scipy.stats import chi2 as _chi2
print(f"  LR joint bi-exponential vs exponential per site: {ev['lr_obs']:.0f}; parametric-bootstrap null "
      f"({len(ev['lr_null'])} sims) max {ev['lr_null'].max():.1f}, 99th pct {np.percentile(ev['lr_null'], 99):.1f}"
      f" -> p < {1 / (len(ev['lr_null']) + 1):.3f}")
print(f"  LR shared vs separate timescales: {ev['lr_shared']:.2f}, chi2(2) p = {_chi2.sf(ev['lr_shared'], 2):.2f}")
print("  Long share of t > t0 with timescales pinned to the joint fit (95 % day-block):")
for _, r in ev["issr"].iterrows():
    extra = ""
    if r.subset == "ISSR":
        extra = (f"; ISSR alone, one exponential tau = {r.tau_single:.1f} [{r.tau_single_lo:.1f}, {r.tau_single_hi:.1f}] s,"
                 f" LR for a second component {r.lr_biexp_vs_exp:.1f}"
                 f" (free bi-exp: t_short {r.free_t_short:.2f}, t_long {r.free_t_long:.1f}, f_long {r.free_f_long:.2f})")
    print(f"    {r.site:6s} {r.subset:8s} n={r.n:5d}  f_long {100 * r.f_long:5.1f} [{100 * r.f_long_lo:5.1f}, {100 * r.f_long_hi:5.1f}] %{extra}")
print("  Share of detections in ERA5 ISSR, lifetimes < 30 s vs >= 30 s (95 % day-block):")
for _, r in ev["issr_split"].iterrows():
    print(f"    {r.sites:6s}  < 30 s {100 * r.below:4.1f} [{100 * r.below_lo:4.1f}, {100 * r.below_hi:4.1f}] % (n={r.n_below})"
          f"   >= 30 s {100 * r.above:4.1f} [{100 * r.above_lo:4.1f}, {100 * r.above_hi:4.1f}] % (n={r.n_above})")
loc = res["local"]
print("  Local e-folding time, no fit (95 % day-block), first and last windows:")
for s in SITES:
    l = loc[loc.site == s]
    for _, r in pd.concat([l.head(3), l.tail(3)]).iterrows():
        print(f"    {s:6s} {r.lo:5.1f}-{r.hi:5.1f} s: {1 / r.rate:5.1f} [{1 / r.rate_hi:5.1f}, {1 / r.rate_lo:5.1f}] s")

# %% Report
pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 3)
comp = res["comparison"].copy()
comp["daic"] = comp.aic - comp.groupby("site").aic.transform("min")
print(f"\n{res['n_days']} days\n\n3. Model comparison on the Part 1 windows "
      "(dll: log-lik minus the bi-exponential's; Vuong 95 % from day-block replicates; CV mean [min, max] over fold sets)")
for s in SITES:
    c = comp[comp.site == s].sort_values("aic")
    print(f"\n  {s} (n = {c.n.iloc[0]}, window {FIT_WINDOWS[s][0]:g}-{FIT_WINDOWS[s][1]:g} s)")
    for _, r in c.iterrows():
        par = {k: r[k] for k in ("t_short", "t_long", "f_long", "alpha", "tau", "exp_window_share", "median",
                                 "sigma", "weibull_k", "lam") if k in r and pd.notna(r[k])}
        print(f"    {r.model:26s} k={r.n_par}  dAIC {r.daic:7.1f}   dll {r.dll_vs_biexp:+7.1f} [{r.dll_lo:+6.1f}, {r.dll_hi:+6.1f}]"
              f"   CV dll {r.cv_dll_vs_biexp:+7.1f} [{r.cv_dll_min:+6.1f}, {r.cv_dll_max:+6.1f}]   "
              + ", ".join(f"{k}={v:.3g}" for k, v in par.items()))

scan = res["scan"]
print("\n2. Window sensitivity, bi-exponential per site (95 % day-block, "
      f"{N_SCAN_BOOT} replicates); other models' shape parameters alongside")
for s in SITES:
    for kind in ("t0", "tmax"):
        print(f"  {s} varying {kind}:")
        for _, r in scan[(scan.site == s) & (scan.kind == kind)].iterrows():
            print(f"    {r.t0:4g}-{r.tmax:4g} s n={r.n:5d}  t_short {r.t_short:5.2f} [{r.t_short_lo:5.2f}, {r.t_short_hi:5.2f}]"
                  f"  t_long {r.t_long:5.1f} [{r.t_long_lo:5.1f}, {r.t_long_hi:5.1f}]"
                  f"  f_long {r.f_long:.3f} [{r.f_long_lo:.3f}, {r.f_long_hi:.3f}]"
                  f" | PL+exp alpha {r['Power law + exponential|alpha']:.2f} tau {r['Power law + exponential|tau']:5.1f}"
                  f" exp share {r['Power law + exponential|exp_window_share']:.2f}"
                  f" | PLtr+exp alpha {r['Power-law transients + exp. long|alpha']:.2f} tau {r['Power-law transients + exp. long|tau']:5.1f}"
                  f" | PL-cut alpha {r['Power law, exp. cutoff|alpha']:.2f} tau {r['Power law, exp. cutoff|tau']:6.1f}"
                  f" | LN median {r['Lognormal|median']:.2f} sigma {r['Lognormal|sigma']:.2f}")
print("\n  Joint fit (shared timescales); t_max varies SIRTA's window, COBALT capped at 50 s")
print(res["joint_scan"].to_string(index=False))

jb = res["joint_boot"]
print("\n4. Joint fit, day-block bootstrap: point, 95 %, and correlations")
for c in jb.columns:
    lo, hi = np.percentile(jb[c][1:], [2.5, 97.5])
    print(f"    {c:15s} {jb[c][0]:.3f} [{lo:.3f}, {hi:.3f}]")
print(jb.iloc[1:].corr().round(2).to_string())

print("\n1. Local decay rate (1/s) by window; data with 95 % interval, and fitted models through the same estimator")
loc = res["local"]
print(loc.drop(columns=["rate_lo", "rate_hi"]).assign(ci=[f"[{a:.3f}, {b:.3f}]" for a, b in zip(loc.rate_lo, loc.rate_hi)])
      .to_string(index=False))

print("\n5. Model-free target, observed lifetime > E: t_subl vs RHi (95 % day-block; p = share of replicates with t_subl <= RHi)")
for _, r in res["classification"].iterrows():
    print(f"  {r.site:6s} E={r.event:4g} s (event share {100 * r.event_share:4.1f} %, n={r.n}):"
          f"  AUC t_subl {r.tsubl_auc:.3f} RHi {r.rhi_auc:.3f}  diff {r.diff_auc:+.3f} [{r.diff_auc_lo:+.3f}, {r.diff_auc_hi:+.3f}] p={r.diff_auc_p_le0:.3f}"
          f" | PSS@30 s/100 % {r.tsubl_pss_ref:.3f}/{r.rhi_pss_ref:.3f} diff {r.diff_pss_ref:+.3f} [{r.diff_pss_ref_lo:+.3f}, {r.diff_pss_ref_hi:+.3f}]"
          f" | best PSS {r.tsubl_pss_best:.3f} ({r.tsubl_best:.3g} s) / {r.rhi_pss_best:.3f} ({100 * r.rhi_best:.3g} %)"
          f" diff {r.diff_pss_max:+.3f} [{r.diff_pss_max_lo:+.3f}, {r.diff_pss_max_hi:+.3f}]")

# %% Figure
def err(est, lo, hi):
    """Error-bar lengths, clipped at zero (a percentile interval need not contain the point)."""
    return np.clip([np.asarray(est - lo, float), np.asarray(hi - est, float)], 0, None)


SITE_C = {"COBALT": "C0", "SIRTA": "C1"}
MODEL_LS = {"Bi-exponential": ("k", "-"), "Power-law transients + exp. long": ("k", "--"),
            "Power law": ("0.5", ":"), "Lognormal": ("0.5", "-.")}
fig, axes = plt.subplots(3, 2, figsize=(16 / 2.54, 17 / 2.54))
(ax_lc, ax_ls), (ax_t0, ax_tm), (ax_sc, ax_mc) = axes

# (a, b) Local e-folding time
loc = res["local"]
for ax, s in ((ax_lc, "COBALT"), (ax_ls, "SIRTA")):
    l = loc[loc.site == s]
    ax.errorbar(l.t_mid, 1 / l.rate, yerr=err(1 / l.rate, 1 / l.rate_hi, 1 / l.rate_lo),
                fmt="o", ms=2.5, color=SITE_C[s], capsize=1.5, label=f"{s} (factor-2 windows)")
    for name, (c, ls) in MODEL_LS.items():
        ax.plot(l.t_mid, 1 / l[f"model|{name}"], color=c, ls=ls, lw=0.8, label=name)
    ax.axvline(FIT_WINDOWS[s][0], color="0.6", lw=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2, 100)
    ax.set_ylim(1, 100)
    ax.set_xlabel("Window centre / s")
    ax.set_ylabel("Local e-folding time / s")
ax_lc.legend(loc="upper left", fontsize="x-small")
ax_ls.legend(handles=ax_ls.get_legend_handles_labels()[0][-1:], loc="upper left", fontsize="x-small")

# (c, d) Window sensitivity of the bi-exponential timescales, with what a
# scale-free tail would give (timescale proportional to the window edge)
scan, js = res["scan"], res["joint_scan"]
for ax, kind, xcol, ref in ((ax_t0, "t0", "t0", 3.0), (ax_tm, "tmax", "tmax", None)):
    for i, s in enumerate(SITES):
        sc_ = scan[(scan.site == s) & (scan.kind == kind)]
        dx = (-1) ** i * (0.04 if kind == "t0" else 0.6)
        for key, mk in (("t_short", "o"), ("t_long", "s")):
            ax.errorbar(sc_[xcol] + dx, sc_[key], yerr=err(sc_[key], sc_[f"{key}_lo"], sc_[f"{key}_hi"]),
                        fmt=mk, ms=2.5, color=SITE_C[s], capsize=1.5, lw=0.8)
            # Proportional scaling from the Part 1 window
            r0 = sc_[sc_[xcol] == (ref if ref is not None else FIT_WINDOWS[s][1])].iloc[0]
            xx = np.linspace(sc_[xcol].min(), sc_[xcol].max(), 50)
            if (kind == "t0") == (key == "t_short"):
                ax.plot(xx, r0[key] * xx / r0[xcol], color=SITE_C[s], lw=0.5, ls=":")
    j = js[js.kind == kind]
    for key in ("t_short", "t_long"):
        ax.plot(j.value, j[key], color="k", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(1, 100)
    ax.set_ylabel("Fitted timescale / s")
ax_t0.set_xlabel(r"Window floor $t_0$ / s ($t_\mathrm{max}$ as Part 1)")
ax_tm.set_xlabel(r"Window ceiling $t_\mathrm{max}$ / s ($t_0$ = 3 s)")
ax_t0.legend(handles=[
    plt.Line2D([], [], ls="", marker="o", ms=2.5, color="0.3", label=r"$t_\mathrm{short}$"),
    plt.Line2D([], [], ls="", marker="s", ms=2.5, color="0.3", label=r"$t_\mathrm{long}$"),
    plt.Line2D([], [], color="k", lw=0.8, label="Joint fit"),
    plt.Line2D([], [], color="0.3", lw=0.5, ls=":", label="Scale-free (proportional)"),
], loc="upper left", fontsize="x-small", ncols=2)

# (e) Bootstrap scatter of the joint fit
jb = res["joint_boot"]
for s in SITES:
    ax_sc.plot(jb.t_long[1:], jb[f"f_long_{s}"][1:], ".", ms=1, alpha=0.4, color=SITE_C[s], mec="none")
    ax_sc.plot(jb.t_long[0], jb[f"f_long_{s}"][0], "o", ms=3.5, mfc="white", color=SITE_C[s],
               label=rf"{s} ($r$ = {np.corrcoef(jb.t_long[1:], jb[f'f_long_{s}'][1:])[0, 1]:.2f})")
ax_sc.set_xlabel(r"Joint $t_\mathrm{long}$ / s")
ax_sc.set_ylabel(r"Long-mode share $f_\mathrm{long}$")
ax_sc.set_ylim(0, 1)
ax_sc.legend(loc="upper right", fontsize="x-small")

# (f) Model comparison: log-likelihood relative to the bi-exponential, AIC-penalised
comp = res["comparison"]
order = [m for m in MODELS if m != "Exponential"]
for i, s in enumerate(SITES):
    c = comp[comp.site == s].set_index("model").loc[order]
    pen = c.n_par - N_PAR["Bi-exponential"]
    y = np.arange(len(order)) + (-1) ** i * 0.15
    ax_mc.errorbar(c.dll_vs_biexp - pen, y, xerr=err(c.dll_vs_biexp, c.dll_lo, c.dll_hi),
                   fmt="o", ms=2.5, color=SITE_C[s], capsize=1.5, lw=0.8, label=f"{s}, full data")
    ax_mc.plot(c.cv_dll_vs_biexp, y, "x", ms=3, color=SITE_C[s], label=f"{s}, day CV")
ax_mc.axvline(0, color="k", lw=0.5)
ax_mc.set_yticks(np.arange(len(order)), [m.replace("Power-law transients + exp. long",
                                                    r"PL transients + exp. ($\tau \geq$ 10 s)")
                                        for m in order], fontsize="x-small")
ax_mc.invert_yaxis()
ax_mc.set_xlim(-100, 20)
ax_mc.set_xlabel("Log-likelihood relative to the bi-exponential (AIC-penalised)")
ax_mc.legend(loc="center left", fontsize="x-small")

for ax, lab in zip(axes.flat, "abcdef"):
    ax.set_title(f"({lab})", loc="left", fontsize="small")
FIG.parent.mkdir(exist_ok=True)
fig.savefig(FIG)
print(f"Wrote {FIG}")
