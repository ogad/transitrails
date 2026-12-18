"""
How sharply does the modelled sublimation time sort observed lifetimes into
the two modes of the Part 1 bi-exponential, compared with ERA5 humidity?

fig07_tsubl.pdf splits detections at t_subl = 30 s (ERA5 meteorology at the
detection; RHi >= 1 counts as t_subl = inf). Here the long-mode share is
measured as a function of t_subl and of RHi, and the 30 s split is compared
with the ISSR split (RHi >= 100 %).

Mixture: the likelihood of paper/bi_exponential.py, with both timescales pinned
to Part 1 (the joint two-site bulk fit, as fig07 (c)). Mode membership is
latent; long-mode shares are quoted for contrails with t > T0
(window-corrected), as f_long in Part 1.

1. Sigmoid. The long-mode share is a logistic function of the predictor,
   pi(x) = 1 / (1 + exp(-(b0 + b1 x))), fitted inside the mixture likelihood
   (x = log10 t_subl over finite t_subl, or x = RHi over all detections). Its
   midpoint x50 (pi = 0.5) is compared with the a-priori 30 s, and its
   10-90 % transition with the spread of the detections: the share of
   detections inside the transition is the share the predictor leaves
   ambiguous.
2. Binned shares, as a model-free-in-x check of the sigmoid: detections are
   partitioned at every threshold of each predictor, the long-mode fraction
   is fitted once per partition bin, and every split quantity (class shares,
   hit and false-alarm rates) is a sum over those
   bins, so the totals of each mode do not change with the threshold.
3. Splits, "long-lived if predictor >= threshold": H = share of the long mode
   classed long-lived, F = share of the transient mode classed long-lived
   (the Peirce skill score H - F is printed too). The share of contrails put
   in the wrong mode is deliberately not used: it is dominated by the base
   rate (with the observed event below, every rule scores within a few points
   of assigning everything to the larger group).
   Uncertainty in the best threshold: the best threshold is chosen on the
   point estimate, and every threshold is compared with it, paired within
   each day-block replicate (shortfall = PSS(best) - PSS(threshold), on the
   same resampled days). The near-optimal range is the run of thresholds
   around the best whose shortfall has a 95 % interval reaching zero, i.e.
   thresholds not significantly worse than the best. Pairing cancels the
   day-to-day variation that moves all thresholds' scores together, so the
   range is narrower than comparing each PSS with the interval at the best.
4. Checks: the share of observed lifetimes > EVENT_T on each side of each
   split (no mixture), and free timescales per t_subl class against the
   pinned ones.

Intervals: day-block bootstrap (transitrails.day_bootstrap), one draw of days
shared by both sites; everything is refitted in each replicate except the
pinned timescales. Detections where the SAC is not met at ERA5 (t_subl NaN,
RHi < 1) are left out of everything, for both predictors.
"""
# %%
from transitrails.paths import OUTPUT_DIR
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.stats import chi2, spearmanr

from paper.tsubl_heatmap import sublimation_time
from paper.bi_exponential import BOUNDS, FIT_WINDOWS, P0_CANDIDATES, T0, fit_joint, in_window
from transitrails.camera.daylight import in_analysis
from transitrails.day_bootstrap import DayBootstrap
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

ROOT = Path(__file__).parent.parent
OUT = OUTPUT_DIR
SITES = ["COBALT", "SIRTA"]
T_CUT = 30.0  # s
ISSR = 1.0
# Thresholds; each predictor's detections are partitioned at all of them.
# t_subl = inf is the ISSR class, so its last threshold is the ISSR split.
# Fine grids, keeping round values: t_subl ~13 per decade (steps of 10-20 %)
# from 2 to 1000 s; RHi every 2.5 % from 10 to 125 %. The display and mode-
# distribution edges below are included explicitly, as they must be thresholds.
_MANTISSAE = (1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 7.5, 8, 9)
THRESHOLDS = {
    "tsubl": sorted({round(m * 10**k, 6) for k in range(0, 3) for m in _MANTISSAE if m * 10**k >= 2}
                    | {1000.0}) + [np.inf],
    "rhi": sorted({round(v, 3) for v in np.arange(0.1, 1.2501, 0.025)}),
}
# Finer thresholds for the skill curves: 1 s in t_subl up to 120 s (the log grid
# above that), 1 percentage point in RHi. The mixture fraction is fitted only in
# the THRESHOLDS bins; a fine threshold inside a bin splits it using each
# detection's posterior probability of the long mode (its lifetime and the bin's
# fitted fraction), so the fine curves pass exactly through the coarse ones at
# the bin edges and no fraction is fitted to a handful of detections.
FINE_THRESHOLDS = {
    "tsubl": [float(v) for v in range(2, 121)] + [v for v in THRESHOLDS["tsubl"] if v > 120],
    "rhi": [round(v, 2) for v in np.arange(0.10, 1.2501, 0.01)],
}
COLUMN = {"tsubl": "tsubl_eff", "rhi": "rhi"}
# Display bins (lower edges after the first bin; each a threshold above)
SHOW = {
    "tsubl": [5, 7.5, 10, 15, 20, 25, 30, 40, 60, 100, 200, np.inf],
    "rhi": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0],
}
# Sigmoid predictor transform, centred for conditioning
SIG_X = {"tsubl": lambda v: np.log10(v / T_CUT), "rhi": lambda v: (v - 0.8) / 0.1}
SIG_INV = {"tsubl": lambda z: T_CUT * 10**z, "rhi": lambda z: 0.8 + 0.1 * z}
SIG_GRID = {"tsubl": np.logspace(0, 3, 121), "rhi": np.linspace(0, 1.2, 121)}
LOGIT90 = np.log(9.0)
EVENT_T = 15.0  # s, model-free check: event = observed lifetime > EVENT_T
# The slow checks (free timescales per class, Spearman) add ~10 min; off by default
RUN_CHECKS = False
# Distribution of each mode over the predictor (fig07 c, d): lower edges of the
# bins after the first (each a threshold above), and where the open first and
# last bins are drawn. t_subl > 1000 s and ISSR (inf) are shown beside the axis.
MODE_EDGES = {
    "tsubl": [3, 5, 7.5, 10, 15, 20, 25, 30, 40, 60, 100, 200, 500, 1000, np.inf],
    "rhi": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1],
}
DRAW_LIMITS = {"tsubl": (1.0, None), "rhi": (0.0, 1.3)}
for _pred, _edges in list(SHOW.items()) + list(MODE_EDGES.items()) + [("tsubl", [T_CUT]), ("rhi", [ISSR])]:
    _missing = [e for e in _edges if e not in THRESHOLDS[_pred]]
    assert not _missing, (_pred, _missing)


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


cobalt = pd.concat(
    [load(f"measured_detections_cobalt_{c}_xarray.pq", f"detection_meteorology_cobalt_{c}_xarray.pq", c)
     for c in ["3-7", "5-1", "5-3", "5-4"]],
    ignore_index=True,
)
sirta = load("measured_detections_sirta_xarray.pq", "detection_meteorology_sirta_xarray.pq", "srf02-01")
cobalt["site"], sirta["site"] = "COBALT", "SIRTA"
df = pd.concat([cobalt, sirta], ignore_index=True)

# t_subl = inf where ERA5 is ice-supersaturated; NaN left only where the SAC fails
df["tsubl_eff"] = df.tsubl.where(df.rhi < ISSR, np.inf)
no_sac = df.tsubl_eff.isna()
lo_win = df.site.map(lambda s: FIT_WINDOWS[s][0])
hi_win = df.site.map(lambda s: FIT_WINDOWS[s][1])
in_win = (df.contrail_lifetime_s > lo_win) & (df.contrail_lifetime_s < hi_win)
print("Detections in daylight, by site:")
print(pd.DataFrame({
    "all": df.groupby("site").size(),
    "no SAC (dropped)": df[no_sac].groupby("site").size(),
    "in fit window": df[in_win & ~no_sac].groupby("site").size(),
}))
d = df[in_win & ~no_sac].reset_index(drop=True)

bs = DayBootstrap(d.time)
W = bs.W[:, bs.day_index(d.time)]  # (B+1, n) per-detection replicate weights; row 0 = data
N_REP = W.shape[0]

# Timescales pinned to Part 1: the joint two-site bulk fit to all daylight
# detections, as fig07 (c) and the Part 1 table (4.4 s and 22.9 s).
bulk_fit = fit_joint([
    (in_window(df.contrail_lifetime_s[df.site == s].dropna(), *FIT_WINDOWS[s]), *FIT_WINDOWS[s])
    for s in SITES
])
TAU_SHORT, TAU_LONG = bulk_fit.x[-2:]
print(f"\nTimescales pinned to the Part 1 bulk fit: t_short = {TAU_SHORT:.2f} s, t_long = {TAU_LONG:.2f} s")


# %% Mixture pieces with pinned timescales
def components(t, x_min, x_max):
    """Per-detection densities of the transient and long modes, each normalised over the window."""
    span, u = x_max - x_min, t - x_min
    a = np.exp(-u / TAU_SHORT) / TAU_SHORT / -np.expm1(-span / TAU_SHORT)
    b = np.exp(-u / TAU_LONG) / TAU_LONG / -np.expm1(-span / TAU_LONG)
    return a, b


def window_masses(x_min, x_max):
    span = x_max - x_min
    return -np.expm1(-span / TAU_SHORT), -np.expm1(-span / TAU_LONG)


def window_share(a, b, Wm, n_iter=40):
    """MLE of the transient share of in-window detections, g, per replicate. Wm is (B+1, n).

    The log-likelihood sum(w log(g a + (1 - g) b)) is concave in g, so clipped
    Newton steps converge; this is the bi_exponential likelihood reparametrised
    from the share of t > x_min to the share of the window.
    """
    g = np.full(Wm.shape[0], 0.5)
    diff = a - b
    for _ in range(n_iter):
        r = diff / (g[:, None] * a + (1 - g[:, None]) * b)
        g_new = np.clip(g + (Wm * r).sum(1) / np.maximum((Wm * r**2).sum(1), 1e-300), 0.0, 1.0)
        done = np.max(np.abs(g_new - g)) < 1e-10
        g = g_new
        if done:
            break
    return g


def mode_counts(a, b, Wm, x_min, x_max):
    """(transient, long) counts of contrails with t > x_min, per replicate."""
    g = window_share(a, b, Wm)
    m_A, m_B = window_masses(x_min, x_max)
    return Wm.sum(1) * g / m_A, Wm.sum(1) * (1 - g) / m_B


def skill(T, L):
    """Split scores at each threshold k (long-lived if x >= threshold k) from per-bin counts.

    T, L are (B+1, K+1) counts of the negative / positive class in the K+1
    partition bins; bin j holds threshold[j-1] <= x < threshold[j].
    """
    T_hi = np.cumsum(T[:, ::-1], 1)[:, ::-1][:, 1:]
    L_hi = np.cumsum(L[:, ::-1], 1)[:, ::-1][:, 1:]
    return skill_hi(T_hi, L_hi, T.sum(1, keepdims=True), L.sum(1, keepdims=True))


def skill_hi(T_hi, L_hi, T_tot, L_tot):
    """Split scores from the counts above each threshold, (B+1, K), and the totals, (B+1, 1)."""
    N = L_tot + T_tot
    H, F = L_hi / L_tot, T_hi / T_tot
    base = np.repeat(L_tot / N, H.shape[1], 1)
    return dict(
        H=H, F=F, pss=H - F, q=(L_hi + T_hi) / N,
        f_above=L_hi / (L_hi + T_hi),
        f_below=(L_tot - L_hi) / (N - L_hi - T_hi),
        base=base,
    )


def sigmoid_nll(beta, x, A, B, m_A, m_B, w):
    """Mixture nll with long-mode share of t > x_min = expit(b0 + b1 x); A, B unnormalised densities."""
    z = beta[0] + beta[1] * x
    log_p, log_q = log_expit(z), log_expit(-z)  # long, transient shares
    log_num = np.logaddexp(log_q + np.log(A), log_p + np.log(B))
    log_den = np.log(np.exp(log_q) * m_A + np.exp(log_p) * m_B)
    return -(w @ (log_num - log_den))


def fit_sigmoid(x, t, w, x_min, x_max, p0):
    span, u = x_max - x_min, t - x_min
    A, B = np.exp(-u / TAU_SHORT) / TAU_SHORT, np.exp(-u / TAU_LONG) / TAU_LONG
    m_A, m_B = window_masses(x_min, x_max)
    r = minimize(sigmoid_nll, p0, args=(x, A, B, m_A, m_B, w), method="BFGS")
    return r.x


# %% Partition fits: binned shares and split scores
fits = {}  # (site, predictor) -> dict of per-replicate arrays
for s in SITES:
    x_min, x_max = FIT_WINDOWS[s]
    idx = np.flatnonzero(d.site.values == s)
    t_s = d.contrail_lifetime_s.values[idx]
    a_s, b_s = components(t_s, x_min, x_max)
    event = t_s > EVENT_T
    for pred, thr in THRESHOLDS.items():
        x_s = d[COLUMN[pred]].values[idx]
        bins = np.searchsorted(thr, x_s, side="right")
        nb = len(thr) + 1
        T, L, E0, E1 = (np.zeros((N_REP, nb)) for _ in range(4))
        m_A, m_B = window_masses(x_min, x_max)
        post = np.zeros((N_REP, len(idx)))  # posterior probability of the long mode
        for j in range(nb):
            m = bins == j
            Wm = W[:, idx[m]]
            g = window_share(a_s[m], b_s[m], Wm)[:, None]
            T[:, j], L[:, j] = Wm.sum(1) * g[:, 0] / m_A, Wm.sum(1) * (1 - g[:, 0]) / m_B
            post[:, m] = (1 - g) * b_s[m] / (g * a_s[m] + (1 - g) * b_s[m])
            E0[:, j], E1[:, j] = W[:, idx[m & ~event]].sum(1), W[:, idx[m & event]].sum(1)
        sk = skill(T, L)
        # Fine thresholds: suffix sums of per-detection expected counts, sorted by x
        order = np.argsort(x_s, kind="stable")
        W_o = W[:, idx[order]]
        L_d, T_d = W_o * post[:, order] / m_B, W_o * (1 - post[:, order]) / m_A
        suffix = lambda v: np.hstack([np.cumsum(v[:, ::-1], 1)[:, ::-1], np.zeros((N_REP, 1))])
        k_f = np.searchsorted(x_s[order], FINE_THRESHOLDS[pred], side="left")  # first x >= threshold
        sk["fine"] = skill_hi(suffix(T_d)[:, k_f], suffix(L_d)[:, k_f],
                              T_d.sum(1, keepdims=True), L_d.sum(1, keepdims=True))
        sk["mf"] = skill(E0, E1)
        # Long-mode share in the display bins (unions of partition bins)
        lower = np.r_[-np.inf, thr]  # lower edge of each partition bin
        show = np.searchsorted(SHOW[pred], lower, side="right")
        n_show = len(SHOW[pred]) + 1
        L_show = np.stack([L[:, show == i].sum(1) for i in range(n_show)], 1)
        T_show = np.stack([T[:, show == i].sum(1) for i in range(n_show)], 1)
        sk["f_show"] = L_show / (L_show + T_show)
        det_show = show[bins]
        sk["n_show"] = np.bincount(det_show, minlength=n_show)
        sk["x_show"] = np.array([np.median(x_s[det_show == i]) for i in range(n_show)])
        # Distribution of each mode over the MODE_EDGES bins, as shares of the mode
        mbin = np.searchsorted(MODE_EDGES[pred], lower, side="right")
        n_m = len(MODE_EDGES[pred]) + 1
        sk["dist_long"] = np.stack([L[:, mbin == i].sum(1) for i in range(n_m)], 1) / L.sum(1, keepdims=True)
        sk["dist_transient"] = np.stack([T[:, mbin == i].sum(1) for i in range(n_m)], 1) / T.sum(1, keepdims=True)
        fits[(s, pred)] = sk


def at(s, pred, key, th):
    """Replicate array of a split score at threshold th (fine grid where it has the score)."""
    fine = fits[(s, pred)]["fine"]
    if key in fine and th in FINE_THRESHOLDS[pred]:
        return fine[key][:, FINE_THRESHOLDS[pred].index(th)]
    return fits[(s, pred)][key][:, THRESHOLDS[pred].index(th)]


def best_k(s, pred, key="pss"):
    """Index on the fine grid of the post hoc best threshold (in-sample, so optimistic)."""
    return int(np.argmax(fits[(s, pred)]["fine"][key][0]))


# %% Sigmoid fits
sig = {}  # (site, predictor) -> dict
for s in SITES:
    x_min, x_max = FIT_WINDOWS[s]
    idx_all = np.flatnonzero(d.site.values == s)
    for pred in THRESHOLDS:
        v = d[COLUMN[pred]].values[idx_all]
        use = np.isfinite(v)  # t_subl: ISSR detections (inf) are shown separately
        idx, x = idx_all[use], SIG_X[pred](v[use])
        t = d.contrail_lifetime_s.values[idx]
        betas = np.zeros((N_REP, 2))
        p0 = np.array([0.0, 2.0])
        for k in range(N_REP):
            betas[k] = fit_sigmoid(x, t, W[k, idx], x_min, x_max, p0)
            if k == 0:
                p0 = betas[0]
        b0, b1 = betas[:, :1], betas[:, 1:]
        mid, lo10, hi90 = (SIG_INV[pred]((c - b0[:, 0]) / b1[:, 0]) for c in (0.0, -LOGIT90, LOGIT90))
        # Share of all the site's detections (ISSR included) inside the 10-90 % transition
        v_all = d[COLUMN[pred]].values[idx_all]
        inside = (v_all[None, :] >= lo10[:, None]) & (v_all[None, :] <= hi90[:, None])
        transition = (W[:, idx_all] * inside).sum(1) / W[:, idx_all].sum(1)
        curve = expit(b0 + b1 * SIG_X[pred](SIG_GRID[pred])[None, :])
        sig[(s, pred)] = dict(mid=mid, x10=lo10, x90=hi90, transition=transition, curve=curve)
    print(f"sigmoid fits done: {s}")


# %% Checks: free timescales per t_subl class (shared across sites) vs pinned
def group_nll(a_frac, m_A, m_B, t, w, x_min, x_max):
    lam_A, lam_B = 1 / m_A, 1 / m_B
    u = t - x_min
    log_d = np.logaddexp(np.log(a_frac * lam_A) - lam_A * u, np.log((1 - a_frac) * lam_B) - lam_B * u)
    span = x_max - x_min
    log_mass = np.log(a_frac * -np.expm1(-lam_A * span) + (1 - a_frac) * -np.expm1(-lam_B * span))
    return -(w @ log_d) + w.sum() * log_mass


def fit_free(groups, wg, p_hat):
    G = len(groups)

    def nll(p):
        *fr, m_A, m_B = p
        return sum(group_nll(f, m_A, m_B, g[0], wi, g[1], g[2]) for f, g, wi in zip(fr, groups, wg))

    starts = [[f] * G + [mA, mB] for f, mA, mB in P0_CANDIDATES]
    if p_hat is not None:
        starts = [list(p_hat)] + starts[:2]
    best = None
    for p0 in starts:
        r = minimize(nll, p0, method="L-BFGS-B", bounds=[BOUNDS[0]] * G + BOUNDS[1:])
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best


if RUN_CHECKS:
    cls_idx = {(s, c): np.flatnonzero((d.site == s) & ((d.tsubl_eff >= T_CUT) == (c == "long")))
               for s in SITES for c in ("short", "long")}
    nll_pinned = np.zeros(N_REP)
    for (s, c), idx in cls_idx.items():
        a, b = components(d.contrail_lifetime_s.values[idx], *FIT_WINDOWS[s])
        g = window_share(a, b, W[:, idx])
        nll_pinned -= (W[:, idx] * np.log(g[:, None] * a + (1 - g[:, None]) * b)).sum(1)

    diag = []
    p_cls = {}
    for k in range(N_REP):
        row = {}
        nll_free = 0.0
        for c in ("short", "long"):
            groups = [(d.contrail_lifetime_s.values[cls_idx[(s, c)]], *FIT_WINDOWS[s]) for s in SITES]
            r = fit_free(groups, [W[k, cls_idx[(s, c)]] for s in SITES], p_cls.get(c))
            p_cls.setdefault(c, r.x)
            nll_free += r.fun
            row[f"tau_short_{c}"], row[f"tau_long_{c}"] = r.x[-2:]
            for s, f in zip(SITES, r.x[:2]):
                row[f"{s}_flong_{c}"] = 1 - f
        row["lr"] = 2 * (nll_pinned[k] - nll_free)
        diag.append(row)
        if k % 200 == 0:
            print(f"diagnostic replicate {k}/{N_REP - 1}")
    diag = pd.DataFrame(diag)

    # Share of in-window lifetimes > EVENT_T per class, and rank correlation of
    # lifetime with t_subl inside the short class
    mf = {}
    for s in SITES:
        for c in ("short", "long"):
            idx = cls_idx[(s, c)]
            ev = d.contrail_lifetime_s.values[idx] > EVENT_T
            mf[(s, c)] = W[:, idx[ev]].sum(1) / W[:, idx].sum(1)
        idx = cls_idx[(s, "short")]
        t, x = d.contrail_lifetime_s.values[idx], d.tsubl_eff.values[idx]
        rho = []
        for k in range(N_REP):
            rep = np.repeat(np.arange(len(idx)), W[k, idx].astype(int))
            rho.append(spearmanr(t[rep], x[rep]).statistic)
        mf[(s, "rho")] = np.array(rho)


# %% Report
def show(v, scale=100, nd=1):
    est, (lo, hi) = DayBootstrap.ci(np.asarray(v))
    return f"{est * scale:.{nd}f} [{lo * scale:.{nd}f}, {hi * scale:.{nd}f}]"


def bin_labels(pred):
    e = SHOW[pred]
    if pred == "tsubl":
        return [f"<{e[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(e[:-2], e[1:-1])] + [f">={e[-2]:g}", "ISSR"]
    return [f"<{100 * e[0]:g}"] + [f"{100 * a:g}-{100 * b:g}" for a, b in zip(e[:-1], e[1:])] + [f">={100 * e[-1]:g}"]


print(f"\n{bs.n_days} days, {N_REP - 1} day-block replicates; 95% intervals in brackets")
print(f"Timescales pinned to Part 1: t_short = {TAU_SHORT:.2f} s, t_long = {TAU_LONG:.2f} s")

print("\n1. Sigmoid of the long-mode share against each predictor")
for s in SITES:
    st, sr = sig[(s, "tsubl")], sig[(s, "rhi")]
    print(f"  {s:6s}  t_subl: midpoint {show(st['mid'], 1, 1)} s, 10-90 % from {show(st['x10'], 1, 1)}"
          f" to {show(st['x90'], 1, 1)} s; detections in the transition {show(st['transition'])} %")
    print(f"          RHi:    midpoint {show(sr['mid'])} %, 10-90 % from {show(sr['x10'])} to {show(sr['x90'])} %;"
          f" detections in the transition {show(sr['transition'])} %")
    print(f"          transition share, t_subl minus RHi {show(st['transition'] - sr['transition'])} pp")

print(f"\n2. Long-mode share of t > {T0:g} s (%)")
for s in SITES:
    print(f"  {s:6s}  all {show(at(s, 'tsubl', 'base', T_CUT))}"
          f"   (from the RHi partition: {show(at(s, 'rhi', 'base', ISSR))})")
    print(f"          t_subl < {T_CUT:g} s {show(at(s, 'tsubl', 'f_below', T_CUT))}"
          f"   t_subl >= {T_CUT:g} s {show(at(s, 'tsubl', 'f_above', T_CUT))}")
    print(f"          RHi < 100 % {show(at(s, 'rhi', 'f_below', ISSR))}"
          f"   RHi >= 100 % {show(at(s, 'rhi', 'f_above', ISSR))}")
    for pred in ("tsubl", "rhi"):
        print(f"          by {pred} bin: " + ";  ".join(
            f"{lab}: {show(fits[(s, pred)]['f_show'][:, i], nd=0)} (n={fits[(s, pred)]['n_show'][i]})"
            for i, lab in enumerate(bin_labels(pred))))

print("\n3. Splits: hit rate H, false-alarm rate F (%); Peirce skill score H - F")
for s in SITES:
    kb = best_k(s, "rhi")
    for name, pred, th in ((f"t_subl >= {T_CUT:g} s", "tsubl", T_CUT), ("RHi >= 100 %", "rhi", ISSR),
                           (f"RHi >= {100 * FINE_THRESHOLDS['rhi'][kb]:g} % (best, post hoc)", "rhi", FINE_THRESHOLDS["rhi"][kb])):
        print(f"  {s if pred == 'tsubl' else '':6s}  {name:32s} H {show(at(s, pred, 'H', th))},"
              f" F {show(at(s, pred, 'F', th))}, PSS {show(at(s, pred, 'pss', th), 1, 2)}")
    print(f"          PSS t_subl 30 s minus ISSR {show(at(s, 'tsubl', 'pss', T_CUT) - at(s, 'rhi', 'pss', ISSR), 1, 2)},"
          f" minus best RHi {show(at(s, 'tsubl', 'pss', T_CUT) - fits[(s, 'rhi')]['fine']['pss'][:, kb], 1, 2)}")

def near_optimal(s, pred):
    """Best threshold index, near-optimal index range (paired shortfall not significantly
    above zero), and the paired shortfall array (B+1, K)."""
    pss = fits[(s, pred)]["fine"]["pss"]
    kb = int(np.argmax(pss[0]))
    short = pss[:, [kb]] - pss
    ok = np.percentile(short[1:], 2.5, axis=0) <= 0
    i0, i1 = kb, kb
    while i0 > 0 and ok[i0 - 1]:
        i0 -= 1
    while i1 < len(ok) - 1 and ok[i1 + 1]:
        i1 += 1
    outside = [FINE_THRESHOLDS[pred][j] for j in np.flatnonzero(ok) if j < i0 or j > i1]
    return kb, i0, i1, short, outside


best_rows = []
print("\n3b. Best threshold and the range not significantly worse (paired shortfall in PSS, 95 % intervals)")
for s in SITES:
    for pred, ref, unit, sc in (("tsubl", T_CUT, "s", 1), ("rhi", ISSR, "%", 100)):
        kb, i0, i1, short, outside = near_optimal(s, pred)
        thr = FINE_THRESHOLDS[pred]
        k_ref = thr.index(ref)
        inside = i0 <= k_ref <= i1
        print(f"  {s:6s} {pred:5s}: best {sc * thr[kb]:g} {unit}, near-optimal {sc * thr[i0]:g}-{sc * thr[i1]:g} {unit}"
              f"{' (also ' + ', '.join(f'{sc * v:g}' for v in outside) + ')' if outside else ''};"
              f"  shortfall at {sc * ref:g} {unit}: {show(short[:, k_ref], 1, 3)} ({'inside' if inside else 'outside'})")
        best_rows.append(dict(site=s, predictor=pred, best=thr[kb], lo=thr[i0], hi=thr[i1],
                              ref=ref, ref_inside=inside, ref_shortfall=short[0, k_ref]))
pd.DataFrame(best_rows).to_parquet(ROOT / "paper/cache/tsubl_best_thresholds.pq")

print("\n4. Checks")
print(f"  Share of observed lifetimes > {EVENT_T:g} s (in-window detections, no mixture; %)")
for s in SITES:
    m_t, m_r = fits[(s, "tsubl")]["mf"], fits[(s, "rhi")]["mf"]
    k_t, k_r = THRESHOLDS["tsubl"].index(T_CUT), THRESHOLDS["rhi"].index(ISSR)
    print(f"    {s:6s}  all {show(m_t['base'][:, k_t])};  t_subl < / >= {T_CUT:g} s: {show(m_t['f_below'][:, k_t])}"
          f" / {show(m_t['f_above'][:, k_t])};  RHi < / >= 100 %: {show(m_r['f_below'][:, k_r])} / {show(m_r['f_above'][:, k_r])}")
    print(f"            of lifetimes > {EVENT_T:g} s, share with t_subl >= {T_CUT:g} s {show(m_t['H'][:, k_t])},"
          f" in ISSR {show(m_r['H'][:, k_r])}")
    if RUN_CHECKS:
        print(f"            Spearman(lifetime, t_subl | t_subl < {T_CUT:g} s) {show(mf[(s, 'rho')], 1, 3)}")
if RUN_CHECKS:
    print("  Free timescales per t_subl class (shared across sites)")
    for c in ("short", "long"):
        print(f"    t_subl {'<' if c == 'short' else '>='} {T_CUT:g} s:  t_short {show(diag[f'tau_short_{c}'], 1, 2)} s,"
              f"  t_long {show(diag[f'tau_long_{c}'], 1, 2)} s;  long share "
              + ", ".join(f"{s} {show(diag[f'{s}_flong_{c}'])}" for s in SITES))
    lr = diag.lr.iloc[0]
    print(f"    LR statistic, pinned vs free per-class timescales: {lr:.1f} (4 dof, iid p = {chi2.sf(lr, 4):.2g};"
          " iid ignores same-day clustering)")

# %% Caches: key replicates, and the binned shares and sigmoids for fig07
key = {}
for s in SITES:
    for pred, th in (("tsubl", T_CUT), ("rhi", ISSR)):
        for k_ in ("H", "F", "pss", "f_above", "f_below", "base"):
            key[f"{s}_{pred}_{k_}"] = at(s, pred, k_, th)
        for k_ in ("mid", "x10", "x90", "transition"):
            key[f"{s}_{pred}_sig_{k_}"] = sig[(s, pred)][k_]
pd.DataFrame(key).to_parquet(ROOT / "paper/cache/tsubl_mode_split_replicates.pq")

rows = []
for (s, pred), sk in fits.items():
    for i, lab in enumerate(bin_labels(pred)):
        est, (lo, hi) = DayBootstrap.ci(sk["f_show"][:, i])
        rows.append(dict(kind="bin", site=s, predictor=pred, label=lab, x=sk["x_show"][i],
                         n=sk["n_show"][i], share=est, lo=lo, hi=hi))
    sg = sig[(s, pred)]
    for j, xg in enumerate(SIG_GRID[pred]):
        est, (lo, hi) = DayBootstrap.ci(sg["curve"][:, j])
        rows.append(dict(kind="sigmoid", site=s, predictor=pred, label="", x=xg, n=0, share=est, lo=lo, hi=hi))
    for k_ in ("mid", "x10", "x90"):
        est, (lo, hi) = DayBootstrap.ci(sg[k_])
        rows.append(dict(kind=k_, site=s, predictor=pred, label="", x=est, n=0, share=np.nan, lo=lo, hi=hi))
pd.DataFrame(rows).to_parquet(ROOT / "paper/cache/tsubl_sigmoid.pq")

# Mode distributions for fig07 (c, d): share of each mode per bin, with drawn
# edges x0-x1; t_subl bins beyond the axis are labelled instead
rows = []
for (s, pred), sk in fits.items():
    lo_draw, hi_draw = DRAW_LIMITS[pred]
    edges = [lo_draw] + list(MODE_EDGES[pred]) + [hi_draw]
    for mode in ("transient", "long"):
        for i in range(len(MODE_EDGES[pred]) + 1):
            x0, x1 = edges[i], edges[i + 1]
            label = ""
            if pred == "tsubl" and np.isinf(x0):
                label, x0, x1 = "ISSR", np.nan, np.nan
            elif pred == "tsubl" and np.isinf(x1):
                label, x1 = f">{x0:g}", np.nan
            est, (lo, hi) = DayBootstrap.ci(sk[f"dist_{mode}"][:, i])
            rows.append(dict(site=s, predictor=pred, mode=mode, label=label, x0=x0, x1=x1,
                             share=est, lo=lo, hi=hi))
pd.DataFrame(rows).to_parquet(ROOT / "paper/cache/tsubl_mode_dists.pq")

# Skill curves (point estimate and 95 % interval at every threshold) for fig07 (c)
rows = []
for (s_, pred), sk in fits.items():
    for k, th in enumerate(FINE_THRESHOLDS[pred]):
        out = dict(site=s_, predictor=pred, threshold=th)
        for k_ in ("H", "F", "q", "pss", "base"):
            est, (lo, hi) = DayBootstrap.ci(sk["fine"][k_][:, k])
            out.update({k_: est, f"{k_}_lo": lo, f"{k_}_hi": hi})
        rows.append(out)
pd.DataFrame(rows).to_parquet(ROOT / "paper/cache/tsubl_skill_curves.pq")


# %% LaTeX table body (sites as columns, as the Part 1 ISSR table)
def cell(v, scale=100, nd=0):
    est, (lo, hi) = DayBootstrap.ci(np.asarray(v))
    f = lambda x: f"{x * scale:.{nd}f}"
    return f"{f(est)}~({f(lo)}--{f(hi)})"


def row_of(label, values, **kw):
    return f"{label} & " + " & ".join(cell(v, **kw) for v in values) + r" \\"


def split_row(label, pred, k_, th, **kw):
    return row_of(label, [at(s, pred, k_, th) for s in SITES], **kw)


n_det = {s: (d.site == s).sum() for s in SITES}
tsubl = r"\(t_\text{subl}\)"
flong = r"\(f_\text{long}\)"
lines = [
    r"Detections with \(t_0 < t_\text{obs} < t_\text{max}\) & "
    + " & ".join(f"{n_det[s]:,}".replace(",", "{,}") for s in SITES) + r" \\",
    split_row(rf"{flong}, all detections (\%)", "tsubl", "base", T_CUT),
    r"\addlinespace",
    r"\multicolumn{3}{l}{\emph{Long-mode share as a sigmoid of the predictor}} \\",
    row_of(rf"\quad {tsubl} at the midpoint (\unit{{s}})", [sig[(s, "tsubl")]["mid"] for s in SITES], scale=1),
    row_of(r"\quad RHi at the midpoint (\%)", [sig[(s, "rhi")]["mid"] for s in SITES]),
    row_of(rf"\quad Detections in the 10--90~\% transition, {tsubl} (\%)",
           [sig[(s, "tsubl")]["transition"] for s in SITES]),
    row_of(r"\quad Detections in the 10--90~\% transition, RHi (\%)", [sig[(s, "rhi")]["transition"] for s in SITES]),
    r"\addlinespace",
    r"\multicolumn{3}{l}{\emph{Split at modelled " + tsubl + r" = 30~\unit{s}}} \\",
    split_row(rf"\quad {flong}, {tsubl} \(<\) 30~\unit{{s}} (\%)", "tsubl", "f_below", T_CUT),
    split_row(rf"\quad {flong}, {tsubl} \(\geq\) 30~\unit{{s}} (\%)", "tsubl", "f_above", T_CUT),
    split_row(rf"\quad Long mode with {tsubl} \(\geq\) 30~\unit{{s}} (\%)", "tsubl", "H", T_CUT),
    split_row(rf"\quad Transient mode with {tsubl} \(\geq\) 30~\unit{{s}} (\%)", "tsubl", "F", T_CUT),
    r"\addlinespace",
    r"\multicolumn{3}{l}{\emph{Split at ERA5 RHi = 100~\%}} \\",
    split_row(rf"\quad {flong}, RHi \(<\) 100~\% (\%)", "rhi", "f_below", ISSR),
    split_row(rf"\quad {flong}, RHi \(\geq\) 100~\% (\%)", "rhi", "f_above", ISSR),
    split_row(r"\quad Long mode with RHi \(\geq\) 100~\% (\%)", "rhi", "H", ISSR),
    split_row(r"\quad Transient mode with RHi \(\geq\) 100~\% (\%)", "rhi", "F", ISSR),
    r"\addlinespace",
    r"\multicolumn{3}{l}{\emph{Best split (range not significantly worse)}} \\",
    rf"\quad {tsubl} (\unit{{s}}) & " + " & ".join(
        "{:g}~({:g}--{:g})".format(*(r[k] for k in ("best", "lo", "hi")))
        for r in best_rows if r["predictor"] == "tsubl") + r" \\",
    r"\quad RHi (\%) & " + " & ".join(
        "{:g}~({:g}--{:g})".format(*(100 * r[k] for k in ("best", "lo", "hi")))
        for r in best_rows if r["predictor"] == "rhi") + r" \\",
]
table_path = ROOT / "paper/output/tsubl_split_table_body.tex"
table_path.write_text("\n".join(lines) + "\n")
print(f"\nWrote {table_path}")

# %% Figure: binned shares and sigmoids for both predictors (diagnostic; the paper panel is fig07 (c))
fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 6.5 / 2.54), sharey=True)
for ax, pred in zip(axes, ("tsubl", "rhi")):
    scale = 1 if pred == "tsubl" else 100
    for i, s in enumerate(SITES):
        sk, sg = fits[(s, pred)], sig[(s, pred)]
        est = sk["f_show"]
        lo, hi = np.nanpercentile(est[1:], [2.5, 97.5], axis=0)
        x = sk["x_show"] * scale
        finite = np.isfinite(x)
        ax.errorbar(x[finite], 100 * est[0][finite],
                    yerr=100 * np.abs(np.vstack([lo, hi]) - est[0])[:, finite],
                    fmt="o", ms=2.5, color=f"C{i}", capsize=1.5, label=s)
        c_lo, c_hi = np.percentile(sg["curve"][1:], [2.5, 97.5], axis=0)
        ax.plot(SIG_GRID[pred] * scale, 100 * sg["curve"][0], color=f"C{i}", lw=1.0)
        ax.fill_between(SIG_GRID[pred] * scale, 100 * c_lo, 100 * c_hi, color=f"C{i}", alpha=0.2, lw=0)
    ax.axvline(T_CUT if pred == "tsubl" else 100, color="k", lw=0.8, ls="--")
axes[0].set_xscale("log")
axes[0].set_xlim(1, 1000)
axes[0].set_xlabel(r"Modelled $t_\mathrm{subl}$ / s (finite only)")
axes[1].set_xlim(0, 120)
axes[1].set_xlabel(r"ERA5 RHi / \%")
axes[0].set_ylabel(rf"Long-mode share of $t > {T0:g}$ s / \%")
axes[0].set_ylim(0, 100)
axes[0].legend(loc="upper left")
axes[0].set_title("(a)", loc="left", fontsize="small")
axes[1].set_title("(b)", loc="left", fontsize="small")
fig.savefig(ROOT / "paper/output/tsubl_mode_split.pdf")
