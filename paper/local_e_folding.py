"""
Local e-folding time of the observed lifetime distribution, in windows of
apparent lifetime, for COBALT and SIRTA, with a logistic curve fitted through both.

Estimator (no mixture model): in each lifetime bin (lo, hi), the detections
are fitted with one exponential truncated to the bin, p(t) ~ exp(-t / tau)
on lo < t < hi, by maximum likelihood. The MLE solves
    mean(t - lo) = tau - s / (exp(s / tau) - 1),   s = hi - lo,
so it depends only on the mean lifetime within the bin. tau is the local
e-folding time of the density across the bin (for a pure exponential it is
the e-folding time itself; for a power law t^-alpha it grows as t / alpha).

Windows: each a factor of 2 wide, (lo, 2 lo), with lo = 3 * 2^(k/4) s, so
consecutive windows overlap (each shares ~80 % of its range with the next), so
neighbouring points are correlated; one in four (lo = 3, 6, 12, 24, 48 s)
forms a set of non-overlapping bins (marked * in the printout). Windows stay
inside each site's Part 1 fit window (COBALT 3-50 s, SIRTA 3-110 s); the last
window ends at the window top, (x_max / 2, x_max), unless that nearly repeats
the previous window (COBALT: 25-50 s against 24-48 s, dropped). Points are drawn at the
geometric centre of each window.
Why not narrower or linear bins: the estimate needs the bin wide compared with
tau. Factor-1.6 bins, and linear bins of 4-10 s, leave every bin above
~20-30 s without an upper bound on tau (too few detections and too little
decay across the bin).

Logistic: log tau = log tau_lo + (log tau_hi - log tau_lo) * expit((ln t - ln t_50) / w),
fitted to all windows of both sites together (shared, as the Part 1 joint fit shares
its timescales) by least squares in log tau, weighted by each bin's
bootstrap variance. It is fitted to the rates 1 / tau (residuals in rate,
weighted by their bootstrap standard deviation), because in a few replicates
a bin's density is flat or rising and tau is unbounded. The 10-90 % transition runs from t_50 / 9^w to t_50 * 9^w.

Uncertainty: day-block bootstrap (transitrails.day_bootstrap, 1000 replicates
of calendar days, shared by the two sites); the logistic is refitted in every
replicate, so its intervals account for the overlap between windows (a chi^2
of the fit would not). 95 % percentile intervals; the shaded band is the
pointwise 95 % range of the refitted curves.
"""
# %%
from transitrails.paths import OUTPUT_DIR
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

from paper.bi_exponential import FIT_WINDOWS, fit_joint, in_window
from transitrails.camera.daylight import in_analysis
from transitrails.day_bootstrap import DayBootstrap

ROOT = Path(__file__).parent.parent
OUT = OUTPUT_DIR
SITES = ["COBALT", "SIRTA"]
STEP = 2 ** 0.25  # spacing of the window starts (a quarter-octave)


def windows(x_min, x_max, ratio=2.0, step=STEP):
    """(lo, hi, non-overlapping?) windows of width ratio * lo inside (x_min, x_max)."""
    out, k = [], 0
    while x_min * step**k * ratio <= x_max * (1 + 1e-9):
        lo = x_min * step**k
        out.append((lo, lo * ratio, k % 4 == 0))
        k += 1
    # A last window ending at the top, unless it would nearly repeat the previous one
    if out[-1][1] < x_max * (1 - 1e-9) and x_max / ratio > out[-1][0] * step**0.5:
        out.append((x_max / ratio, x_max, False))
    return out


# %% Data: daylight detections, as lengths.py
def load(site):
    if site == "SIRTA":
        d = pd.read_parquet(OUT / "measured_detections_sirta_xarray.pq")
        d = d[in_analysis(d.time, "srf02-01")]
    else:
        parts = []
        for cam in ["3-7", "5-1", "5-3", "5-4"]:
            p = pd.read_parquet(OUT / f"measured_detections_cobalt_{cam}_xarray.pq")
            parts.append(p[in_analysis(p.time, cam)])
        d = pd.concat(parts, ignore_index=True)
    d = d[d.contrail_lifetime_s.notna()]
    return d.assign(site=site)[["site", "time", "contrail_lifetime_s"]]


df = pd.concat([load(s) for s in SITES], ignore_index=True)
bs = DayBootstrap(df.time)
day = bs.day_index(df.time)
t_all = df.contrail_lifetime_s.values

# Part 1 joint fit, for reference lines
joint = fit_joint([(in_window(t_all[df.site == s], *FIT_WINDOWS[s]), *FIT_WINDOWS[s]) for s in SITES])
T_SHORT, T_LONG = joint.x[-2:]


# %% Local e-folding time per bin
def mean_excess(lam, s):
    """Mean of t - lo for rate lam, truncated to a bin of width s."""
    x = lam * s
    small = np.abs(x) < 1e-6
    xs = np.where(small, 1.0, x)
    return np.where(small, s / 2 - lam * s**2 / 12, s * (1 / xs - 1 / np.expm1(xs)))


def rate_from_mean(m, s, lo=-3.0, hi=5.0, n_iter=60):
    """Invert mean_excess (decreasing in lam) by bisection, vectorised over replicates."""
    a, b = np.full(np.shape(m), lo), np.full(np.shape(m), hi)
    for _ in range(n_iter):
        c = 0.5 * (a + b)
        up = mean_excess(c, s) > m
        a, b = np.where(up, c, a), np.where(up, b, c)
    return 0.5 * (a + b)


rows, rates = [], []
for s in SITES:
    x_min, x_max = FIT_WINDOWS[s]
    for lo, hi, base in windows(x_min, x_max):
        m = (df.site == s).values & (t_all > lo) & (t_all < hi)
        W = bs.W[:, day[m]]
        mean = (W * (t_all[m] - lo)).sum(1) / W.sum(1)
        lam = rate_from_mean(mean, hi - lo)
        # Intervals in rate, then inverted: a replicate can have a flat or rising
        # density across the bin (rate <= 0, tau unbounded), so tau's upper end can be open
        r_lo, r_hi = np.percentile(lam[1:], [2.5, 97.5])
        rows.append(dict(site=s, lo=lo, hi=hi, base=base, t_mid=np.sqrt(lo * hi), n=m.sum(), rate=lam[0],
                         rate_lo=r_lo, rate_hi=r_hi, share_nonpos=np.mean(lam[1:] <= 0),
                         tau=1 / lam[0], tau_lo=1 / r_hi, tau_hi=1 / r_lo if r_lo > 0 else np.inf))
        rates.append(lam)
bins = pd.DataFrame(rows)
rates = np.array(rates).T  # (B+1, n_bins)


# %% Logistic through both sites' bins (in log tau; fitted to the rates, 1 / tau,
# which stay defined in every replicate)
def logistic(p, t):
    l_lo, l_hi, ln_t50, w = p
    return l_lo + (l_hi - l_lo) * expit((np.log(t) - ln_t50) / w)


x = bins.t_mid.values
sigma = rates[1:].std(0)
p0 = [np.log(4.5), np.log(22.0), np.log(15.0), 0.4]
fit = lambda y, start: least_squares(lambda p: (np.exp(-logistic(p, x)) - y) / sigma, start,
                                     bounds=([-np.inf, -np.inf, np.log(3), 0.05], [np.inf, np.inf, np.log(110), 3])).x
P = [fit(rates[0], p0)]
for k in range(1, rates.shape[0]):
    P.append(fit(rates[k], P[0]))
P = np.array(P)
pars = pd.DataFrame({"tau_lo": np.exp(P[:, 0]), "tau_hi": np.exp(P[:, 1]), "t50": np.exp(P[:, 2]),
                     "t10": np.exp(P[:, 2] - P[:, 3] * np.log(9)), "t90": np.exp(P[:, 2] + P[:, 3] * np.log(9))})

t_grid = np.logspace(np.log10(3), np.log10(110), 200)
curves = np.exp(np.array([logistic(p, t_grid) for p in P]))

print(f"{bs.n_days} days, {bs.W.shape[0] - 1} day-block replicates; 95 % intervals")
print(f"Part 1 joint fit: t_short {T_SHORT:.2f} s, t_long {T_LONG:.2f} s")
print("Local e-folding time per window (* = non-overlapping set):")
for _, r in bins.iterrows():
    print(f"  {r.site:6s}{'*' if r.base else ' '} {r.lo:5.1f}-{r.hi:5.1f} s  n={r.n:5d}  tau {r.tau:5.1f} [{r.tau_lo:5.1f}, {r.tau_hi:5.1f}] s"
          f"  (replicates with rate <= 0: {100 * r.share_nonpos:.1f} %)")
print("Logistic (both sites):")
for c in pars:
    lo, hi = np.percentile(pars[c][1:], [2.5, 97.5])
    print(f"  {c:7s} {pars[c][0]:6.1f} [{lo:6.1f}, {hi:6.1f}] s")

# %% Figure
fig, ax = plt.subplots(figsize=(8.5 / 2.54, 6 / 2.54))
band = np.percentile(curves[1:], [2.5, 97.5], axis=0)
ax.fill_between(t_grid, *band, color="0.85", lw=0, zorder=1)
ax.plot(t_grid, curves[0], color="k", lw=1.0, zorder=2, label="Logistic fit (both sites)")
for i, s in enumerate(SITES):
    dx = 1.02 ** (-1 if i == 0 else 1)  # small offset so the error bars don't overlap
    b = bins[bins.site == s]
    hi = np.minimum(b.tau_hi, 1e3)  # open upper ends run off the axis
    ax.errorbar(b.t_mid * dx, b.tau, yerr=np.clip([b.tau - b.tau_lo, hi - b.tau], 0, None),
                fmt="o", ms=2.5, color=f"C{i}", capsize=1, lw=0.6, zorder=3, label=s)
for v, lab in ((T_SHORT, r"$t_\mathrm{short}$"), (T_LONG, r"$t_\mathrm{long}$")):
    ax.axhline(v, color="0.4", lw=0.5, ls=":", zorder=1)
    ax.annotate(lab, (110, v), xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom",
                color="0.4", fontsize="small")
ax.set_xscale("log")
ax.set_xlim(3, 120)
ax.set_ylim(0, 35)
ax.set_xlabel("Apparent lifetime (s)")
ax.set_ylabel("Local e-folding time (s)")
ax.legend(loc="upper left")
fig.savefig(ROOT / "paper/output/local_efolding.pdf")

# %%
