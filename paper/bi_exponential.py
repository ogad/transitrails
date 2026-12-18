"""
Bi-exponential mixture fit to observed contrail lifetimes, shared by
paper/lifetime_fits.py (fitting and uncertainty) and paper/lengths.py (plots).

The fit describes the measured distribution above a common floor, T0. It is
not extrapolated below T0: the exponential form puts its greatest density at
zero lifetime, which is not expected physically (formation and sublimation
both take a finite time), and the cameras carry no information there. So the
mixing fraction is always quoted as a fraction of contrails with t > T0.

Windows:
    T0 = 3 s at both sites: set by SIRTA, whose minimum detected length
        corresponds to ~2.4 s and whose counts rise steeply up to 3 s. COBALT
        resolves ~1 s, but sharing the floor makes the fractions comparable.
    x_max: COBALT 50 s. Against a fit stopped at 45 s, the 45-50 s band is
        not significantly in excess (day-block bootstrap), but 50-55 s is
        (~1.7x), whether from trails censored at the edge of the image region
        or a slower tail; the ceiling is 61 s. SIRTA 110 s: no excess below
        its 111 s ceiling, and its fit is stable for any x_max from 45 s up.

Site fractions are compared with fit_joint (shared timescales). Fitted
separately, the long fraction trades off against t_long, so fractions from
fits with different timescales are not comparable.
"""

import numpy as np
from scipy.optimize import minimize

T0 = 3.0  # s, common lower limit of the fit at both sites
FIT_WINDOWS = {"SIRTA": (T0, 110.0), "COBALT": (T0, 50.0)}

BOUNDS = [(1e-6, 1 - 1e-6), (1e-6, None), (1e-6, None)]

# L-BFGS-B is local: a single start can converge to the degenerate solution
# where a_frac -> 1 and the second component collapses. Multi-start, keep the
# lowest nll.
P0_CANDIDATES = [
    [0.8, 8.0, 40.0],
    [0.5, 5.0, 20.0],
    [0.2, 3.0, 15.0],
    [0.3, 4.0, 25.0],
    [0.5, 3.0, 10.0],
    [0.99, 6.0, 50.0],
]


def neg_log_likelihood(params, data, x_min, x_max):
    """nll of a two-exponential mixture shifted to x_min, normalised over (x_min, x_max).

    params = [a_frac, mean_A, mean_B]; a_frac is the short (transient)
    component's share of contrails with t > x_min. `data` must already be
    restricted to the window.
    """
    a_frac, mean_A, mean_B = params
    if not (0 < a_frac < 1) or mean_A <= 0 or mean_B <= 0:
        return np.inf
    lam_A, lam_B = 1.0 / mean_A, 1.0 / mean_B
    t = data - x_min
    log_a = np.log(a_frac * lam_A) - lam_A * t
    log_b = np.log((1 - a_frac) * lam_B) - lam_B * t
    log_density = np.logaddexp(log_a, log_b)

    # Condition on x_min < T < x_max, so points past x_max (censored near the
    # camera ceiling) cannot pull on the timescales.
    span = x_max - x_min
    log_window_mass = np.log(
        a_frac * -np.expm1(-lam_A * span) + (1 - a_frac) * -np.expm1(-lam_B * span)
    )
    return -np.sum(log_density - log_window_mass)


def in_window(data, x_min, x_max):
    data = np.asarray(data, dtype=float)
    return data[(data > x_min) & (data < x_max)]


def fit_window(data, x_min, x_max, starts=P0_CANDIDATES):
    """Multi-start fit restricted to x_min < t < x_max. Returns the best OptimizeResult, or None."""
    d = in_window(data, x_min, x_max)
    best = None
    for p0 in starts:
        cand = minimize(neg_log_likelihood, p0, args=(d, x_min, x_max),
                        method="L-BFGS-B", bounds=BOUNDS)
        if cand.success and (best is None or cand.fun < best.fun):
            best = cand
    return best


def joint_nll(params, sites):
    """params = [a_frac per site..., mean_A, mean_B]; sites = [(data, x_min, x_max), ...]."""
    *fracs, mean_A, mean_B = params
    return sum(neg_log_likelihood([f, mean_A, mean_B], data, x_min, x_max)
               for f, (data, x_min, x_max) in zip(fracs, sites))


def fit_joint(sites, starts=None):
    """Multi-start fit with timescales shared across sites and a fraction per site.

    `sites` is [(data, x_min, x_max), ...] with data already in its window.
    Returns the best OptimizeResult (x = [a_frac per site..., mean_A, mean_B]), or None.
    """
    if starts is None:
        starts = [[f] * len(sites) + [m_A, m_B] for f, m_A, m_B in P0_CANDIDATES]
    bounds = [BOUNDS[0]] * len(sites) + BOUNDS[1:]
    best = None
    for p0 in starts:
        cand = minimize(joint_nll, p0, args=(sites,), method="L-BFGS-B", bounds=bounds)
        if cand.success and (best is None or cand.fun < best.fun):
            best = cand
    return best


def fraction_above(a_frac, mean_A, mean_B, x_min, t_ref=T0):
    """Short-component share of contrails with t > t_ref, from a fit floored at x_min.

    Only for t_ref inside the measured range (used to compare fits with
    different floors at the common T0). Never use it with t_ref below the
    detection floor: that is the extrapolation this module avoids.
    """
    u_A = np.exp(-(x_min - t_ref) / mean_A)
    u_B = np.exp(-(x_min - t_ref) / mean_B)
    return (a_frac / u_A) / (a_frac / u_A + (1 - a_frac) / u_B)


def window_pdf(t, a_frac, mean_A, mean_B, x_min, x_max):
    """Fitted density on (x_min, x_max), normalised over the window, and its two components.

    NaN outside the window, so plotted curves stop where the fit does.
    """
    t = np.asarray(t, dtype=float)
    span = x_max - x_min
    mass = a_frac * -np.expm1(-span / mean_A) + (1 - a_frac) * -np.expm1(-span / mean_B)
    inside = (t >= x_min) & (t <= x_max)
    pdf_A = np.where(inside, a_frac / mean_A * np.exp(-(t - x_min) / mean_A) / mass, np.nan)
    pdf_B = np.where(inside, (1 - a_frac) / mean_B * np.exp(-(t - x_min) / mean_B) / mass, np.nan)
    return pdf_A + pdf_B, pdf_A, pdf_B
