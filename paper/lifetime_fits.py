# %%
from transitrails.paths import OUTPUT_DIR, TABLES_DIR
from transitrails.record import Tee
from matplotlib import markers
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.load_detection_data import read_monthly_data
from transitrails.camera import load_image_data, get_number_of_images
from scipy.optimize import curve_fit, minimize, minimize_scalar, brentq
from scipy.stats import chi2

from transitrails.sac import t_crit_sac
from transitrails.camera.daylight import ANALYSIS_WINDOW, MIN_SUN_ELEVATION_DEG, in_analysis

# Pressure-dependent SAC (transitrails.sac)


def add_sac(d):
    for col, eta in [("t_crit_central", 0.3), ("t_crit_low", 0.4), ("t_crit_high", 0.2)]:
        d[col] = t_crit_sac(d.t, d.rhi, d.pressure * 100, eta=eta)
    d["delta_t_sac"] = d.t - d.t_crit_central

from paper.bi_exponential import (
    T0, FIT_WINDOWS, BOUNDS as bounds_mle, P0_CANDIDATES as p0_candidates,
    neg_log_likelihood, fit_window, fit_joint, fraction_above, window_pdf,
)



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

    # Daylight only (see transitrails.camera.daylight); SIRTA counterfactual time is "date"
    df_sirta = df_sirta[in_analysis(df_sirta.time, "srf02-01")].reset_index(drop=True)
    df_counter_sirta = df_counter_sirta[
        in_analysis(df_counter_sirta.date, df_counter_sirta.camera)
    ].reset_index(drop=True)

    add_sac(df_sirta)
    add_sac(df_counter_sirta)

    scale_factor_sirta = get_number_of_images("srf02-01", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW) / len(df_counter_sirta)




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
        df_cobalt["camera"] = cam

        dfs_cobalt.append(df_cobalt)

    df_cobalt = pd.concat(dfs_cobalt, ignore_index=True)

    df_counter_cobalt = pd.read_parquet(outdir / "counterfactual_meteorology_cobalt.pq")

    df_counter_cobalt["p_wv"] = (
        df_counter_cobalt.pressure * df_counter_cobalt.q / (0.622 + (1 - 0.622) * df_counter_cobalt.q) * 100
    )
    df_counter_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_counter_cobalt.t)
    df_counter_cobalt["rhi"] = df_counter_cobalt.p_wv / df_counter_cobalt.p_i_sat

    # Daylight only (see transitrails.camera.daylight)
    df_cobalt = df_cobalt[in_analysis(df_cobalt.time, df_cobalt.camera)].reset_index(drop=True)
    df_counter_cobalt = df_counter_cobalt[
        in_analysis(df_counter_cobalt.time, df_counter_cobalt.camera)
    ].reset_index(drop=True)

    add_sac(df_cobalt)
    add_sac(df_counter_cobalt)

    scale_factor_cobalt = get_number_of_images("COBALT", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW) / len(df_counter_cobalt)

    return (df_sirta, df_cobalt), (df_counter_sirta, df_counter_cobalt), (scale_factor_sirta, scale_factor_cobalt)




(df_sirta, df_cobalt), (df_counter_sirta, df_counter_cobalt), (scale_factor_sirta, scale_factor_cobalt) = load_data()

# %%
# Both sites are fit above the common floor T0 (see paper/bi_exponential.py), and
# fractions are quoted for contrails with t > T0, never extrapolated to t = 0.
SITE = "SIRTA"  # or "COBALT"
df = dict(SIRTA=df_sirta, COBALT=df_cobalt)[SITE]
X_MIN_TRUSTED, X_MAX_TRUSTED = FIT_WINDOWS[SITE]

RES = 2 # s
NUM_BINS = int((X_MAX_TRUSTED-X_MIN_TRUSTED)/ RES)

# ==========================================
# 1. SETUP: YOUR DATA
# ==========================================
# REPLACE THIS BLOCK with: data = np.loadtxt('your_data.csv')
# Generating synthetic "Hockey Stick" data (Bi-Exponential)
# Population A: Short, Mean=5
# Population B: Long, Mean=50
raw_data = df.contrail_lifetime_s
# raw_data = df[df.rhi>1.0].contrail_lifetime_s

# ==========================================
# 2. CONFIGURATION
# ==========================================
# The "Blind Spot": We trust data only above this length
# X_MIN_TRUSTED = 1.
# Number of bins for the histogram (critical for resolution)


# ==========================================
# 3. PRE-PROCESSING
# ==========================================
# Filter data to keep only what we trust
valid_data = raw_data[raw_data > X_MIN_TRUSTED]

# Create the Histogram
# We use 'density=True' so the area sums to 1 (easier to compare)
counts, bin_edges = np.histogram(valid_data, bins=NUM_BINS, range=(X_MIN_TRUSTED, X_MAX_TRUSTED), density=True)

# Calculate Bin Centers (these are our 'x' coordinates for fitting)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# ==========================================
# 4. THE MODEL
# ==========================================
# We fit a Bi-Exponential Model
# We shift x by x_min so the math starts at 0 relative to the cutoff
def bi_exponential_model(x, a_frac, mean_A, mean_B):
    # Constraint: fractions sum to 1, so B_frac = (1 - a_frac)

    # PDF of A (Exponential)
    lam_A = 1.0 / mean_A
    pdf_A = lam_A * np.exp(-lam_A * (x - X_MIN_TRUSTED))
    # pdf_A = lam_A * np.exp(-lam_A * (x))


    # PDF of B (Exponential)
    lam_B = 1.0 / mean_B
    pdf_B = lam_B * np.exp(-lam_B * (x - X_MIN_TRUSTED))
    # pdf_B = lam_B * np.exp(-lam_B * (x))


    # Mixed PDF
    return a_frac * pdf_A + (1 - a_frac) * pdf_B

def log_bi_exponential_model(x, a_frac, mean_A, mean_B):
    # Log of the Bi-Exponential Model (for better numerical stability)
    lam_A = 1.0 / mean_A
    lam_B = 1.0 / mean_B

    log_pdf_A = np.log(lam_A) - lam_A * (x - X_MIN_TRUSTED)
    log_pdf_B = np.log(lam_B) - lam_B * (x - X_MIN_TRUSTED)

    # Use log-sum-exp for numerical stability
    max_log = np.maximum(log_pdf_A + np.log(a_frac), log_pdf_B + np.log(1 - a_frac))
    return max_log + np.log(np.exp(log_pdf_A + np.log(a_frac) - max_log) + np.exp(log_pdf_B + np.log(1 - a_frac) - max_log))

# # ==========================================
# # 5. THE SOLVER (Curve_Fit)
# # ==========================================
# # We need reasonable initial guesses or it might fail.
# # Guess: Mixed 50/50, Short Mean = 1/10th of range, Long Mean = 1/2 of range
# guess_mean_A = 8
# guess_mean_B = 40
# p0 = [0.8, guess_mean_A, guess_mean_B]

# # Bounds: Frac [0,1], Means [0, infinity]
# bounds = ([0, 0, 0], [1, np.inf, np.inf])

# try:
#     # Run the Least Squares Fit
#     # popt, pcov = curve_fit(bi_exponential_model, bin_centers, counts, p0=p0, bounds=bounds)
#     popt, pcov = curve_fit(log_bi_exponential_model, bin_centers, np.log(counts + 1e-10), p0=p0, bounds=bounds)

#     # Extract results
#     fit_frac_A, fit_mean_A, fit_mean_B = popt

#     print("=== FIT RESULTS ===")
#     print(f"Population A (Short): {fit_frac_A*100:.1f}%")
#     print(f"   Mean Length A    : {fit_mean_A:.4f}")
#     print(f"Population B (Long) : {(1-fit_frac_A)*100:.1f}%")
#     print(f"   Mean Length B    : {fit_mean_B:.4f}")
#     print("===================")


#     x0 = X_MIN_TRUSTED
#     S_A = np.exp(-x0 / fit_mean_A)
#     S_B = np.exp(-x0 / fit_mean_B)

#     pi_A_full = (fit_frac_A * S_B) / (fit_frac_A * S_B + (1 - fit_frac_A) * S_A)
#     pi_B_full = 1 - pi_A_full
#     print("=== PROPORTION ABOVE CUT-OFF ===")
#     print(f"Proportion in Population A: {pi_A_full*100:.3f}%")
#     print(f"Proportion in Population B: {pi_B_full*100:.3f}%")
#     print("===============================")

#     # ==========================================
#     # 6. PLOTTING
#     # ==========================================
#     # plt.figure(figsize=(10, 6))

#     # Plot Data
#     plt.hist(valid_data, bins=NUM_BINS, density=True, alpha=0.4, color='gray', label='Observed Data')
#     plt.plot(bin_centers, counts, 'ko', label='Bin Centers (Data)', markersize=1)

#     # Plot Fit
#     x_smooth = np.linspace(X_MIN_TRUSTED, X_MAX_TRUSTED, 1000)
#     plt.plot(x_smooth, bi_exponential_model(x_smooth, *popt), 'r-', lw=2, label='Bi-Exponential Fit')

#     # Plot Components
#     lam_A = 1/fit_mean_A
#     comp_A = fit_frac_A * lam_A * np.exp(-lam_A * (x_smooth - X_MIN_TRUSTED))
#     plt.plot(x_smooth, comp_A, 'b--', label='Population A (Short)')

#     lam_B = 1/fit_mean_B
#     comp_B = (1-fit_frac_A) * lam_B * np.exp(-lam_B * (x_smooth - X_MIN_TRUSTED))
#     plt.plot(x_smooth, comp_B, 'g--', label='Population B (Long)')

#     plt.yscale('log') # Log scale is best for bi-exponential
#     plt.title("Mixture Model Resolution (Least Squares)")
#     plt.xlabel("Length")
#     plt.ylabel("Probability Density (Log Scale)")
#     plt.legend()
#     plt.grid(True, which="both", ls="-", alpha=0.2)
#     plt.show()

# except Exception as e:
#     print(f"Fit failed: {e}")
#     print("Try adjusting the 'p0' (initial guesses) manually in the script.")



def get_proportion_A(x, frac_A, mean_A, mean_B):
    # Re-calculate the densities using the fitted params
    # Note: We must include the mixing fractions (frac_A)

    lam_A = 1.0 / mean_A
    lam_B = 1.0 / mean_B

    # Calculate weighted densities
    # (We ignore x_min shift here because it cancels out in the ratio)
    density_A = frac_A * lam_A * np.exp(-lam_A * x)
    density_B = (1 - frac_A) * lam_B * np.exp(-lam_B * x)

    # Avoid division by zero
    total_density = density_A + density_B
    return np.divide(density_A, total_density, where=total_density > 0)

# arr = np.linspace(0, 100)
# arr[get_proportion_A(arr, fit_frac_A, fit_mean_A, fit_mean_B) < .5].min()



# plt.subplots(figsize=(2,4))
# df_counter_cobalt.t.rename('COBALT').plot.box(positions=[.3])
# df_counter_sirta.t.rename('SIRTA').plot.box(positions=[.7])
# plt.xticks([.3, .7], ["COBALT", "SIRTA"])

# plt.subplots(figsize=(2,4))
# df_counter_cobalt.rhi.rename('COBALT').plot.box(positions=[.3])
# df_counter_sirta.rhi.rename('SIRTA').plot.box(positions=[.7])
# plt.xticks([.3, .7], ["COBALT", "SIRTA"])


# ==============================================================================
# MLE FIT — direct on individual observations (no binning)
# ==============================================================================

# neg_log_likelihood, bounds_mle and p0_candidates come from paper.bi_exponential.
# The fitted a_frac is the transient share of contrails with t > X_MIN_TRUSTED;
# it is reported as is, without extrapolating the exponentials below the floor.

# Exclude points past X_MAX_TRUSTED from the fit entirely - the likelihood is
# normalised over the trusted window.
mle_data = valid_data[valid_data < X_MAX_TRUSTED].to_numpy()

result = fit_window(mle_data, X_MIN_TRUSTED, X_MAX_TRUSTED)

tee = Tee(TABLES_DIR / "trail_fitting_mle_fit.txt")
if result is not None:
    mle_frac_A, mle_mean_A, mle_mean_B = result.x
    mle_pi_B = 1 - mle_frac_A  # long-mode share of contrails with t > X_MIN_TRUSTED

    print(f"=== MLE FIT RESULTS ({SITE}, {X_MIN_TRUSTED:g}-{X_MAX_TRUSTED:g} s) ===")
    print(f"Population A (Short): {mle_frac_A*100:.1f}% of t > {X_MIN_TRUSTED:g} s")
    print(f"   e-folding A (t_short)  : {mle_mean_A:.4f} s")
    print(f"Population B (Long) : {mle_pi_B*100:.1f}% of t > {X_MIN_TRUSTED:g} s")
    print(f"   e-folding B (t_long)   : {mle_mean_B:.4f} s")
    print("=======================")

    # Renormalize the plotted density to the trusted window, matching what
    # was actually fit (bi_exponential_model itself integrates to 1 over
    # [x_min, inf), not [x_min, x_max]).
    window_span = X_MAX_TRUSTED - X_MIN_TRUSTED
    window_mass = mle_frac_A * -np.expm1(-window_span / mle_mean_A) + (1 - mle_frac_A) * -np.expm1(-window_span / mle_mean_B)

    x_smooth = np.linspace(X_MIN_TRUSTED, X_MAX_TRUSTED, 1000)
    plt.figure()
    plt.hist(mle_data, bins=NUM_BINS, density=True, alpha=0.4, color='gray', label='Observed Data')
    plt.plot(x_smooth, bi_exponential_model(x_smooth, mle_frac_A, mle_mean_A, mle_mean_B) / window_mass, 'r-', lw=2, label='MLE fit')
    plt.plot(x_smooth, mle_frac_A / mle_mean_A * np.exp(-(x_smooth - X_MIN_TRUSTED) / mle_mean_A) / window_mass, 'b--', label='Transient component')
    plt.plot(x_smooth, (1 - mle_frac_A) / mle_mean_B * np.exp(-(x_smooth - X_MIN_TRUSTED) / mle_mean_B) / window_mass, 'g--', label='Truncation component')
    plt.yscale('log')
    plt.title("Mixture Model — MLE")
    plt.xlabel("Lifetime (s)")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.show()
else:
    print("MLE fit failed: no starting point converged")

tee.close()
# %%
# ==============================================================================
# BULK FIT UNCERTAINTY — all three parameters and the derived fractions.
#
#   Profile likelihood: fix one parameter, re-minimise over the other two, and
#       take the 1 dof likelihood-ratio interval. Assumes every detection is
#       independent.
#   Day-block bootstrap: resample whole days with replacement and refit all
#       three. Detections on the same day share meteorology, traffic and
#       camera conditions, so they are not independent; resampling days keeps
#       that correlation in the interval. The block interval being much wider
#       than the profile one means the day-to-day variability dominates.
# ==============================================================================

PARAM_NAMES = ("a_frac", "mean_A", "mean_B")
BULK_N_BOOT = 1000
BULK_BOOT_SEED = 0


def profile_nll(idx, value, data, x_min, x_max, p_hat):
    """nll minimised over the two free parameters with parameter `idx` held at `value`."""
    free = [i for i in range(3) if i != idx]

    def obj(q):
        p = np.empty(3)
        p[idx], p[free] = value, q
        return neg_log_likelihood(p, data, x_min, x_max)

    res = minimize(obj, np.asarray(p_hat)[free], method='L-BFGS-B',
                   bounds=[bounds_mle[i] for i in free])
    return res.fun


def profile_interval(idx, data, x_min, x_max, p_hat, nll_hat, lo, hi, level=0.95):
    """Profile-likelihood interval on parameter `idx`, searched within [lo, hi]."""
    crit = chi2.ppf(level, 1) / 2.0
    root = lambda v: profile_nll(idx, v, data, x_min, x_max, p_hat) - nll_hat - crit
    v_hat = p_hat[idx]
    v_lo = brentq(root, lo, v_hat) if root(lo) > 0 else lo
    v_hi = brentq(root, v_hat, hi) if root(hi) > 0 else hi
    return v_lo, v_hi


def bootstrap_bulk_by_day(data, days, x_min, x_max, p_hat,
                          n_boot=BULK_N_BOOT, seed=BULK_BOOT_SEED):
    """Day-block bootstrap of the bulk fit. Returns an (n_converged, 3) array.

    Each replicate starts from the full-data solution and from the primary
    fit's p0_candidates: a resample can tip into the degenerate one-population
    solution, and a single start would hide that rather than report it.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(days)
    groups = [data[days == d] for d in uniq]
    starts = [list(p_hat)] + p0_candidates
    params = []

    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        rep = np.concatenate([groups[i] for i in pick])
        best = None
        for p0 in starts:
            cand = minimize(neg_log_likelihood, p0, args=(rep, x_min, x_max),
                            method='L-BFGS-B', bounds=bounds_mle)
            if cand.success and (best is None or cand.fun < best.fun):
                best = cand
        if best is not None:
            params.append(best.x)

    return np.array(params)


tee = Tee(TABLES_DIR / "trail_fitting_bulk_uncertainty.txt")
if result is not None:
    p_hat = result.x
    search = [(1e-6, 1 - 1e-6), (1e-3, 10 * mle_mean_A), (1e-3, 10 * mle_mean_B)]
    prof_ci = [profile_interval(i, mle_data, X_MIN_TRUSTED, X_MAX_TRUSTED, p_hat, result.fun, *search[i])
               for i in range(3)]

    in_window = valid_data[valid_data < X_MAX_TRUSTED]
    mle_days = pd.to_datetime(df.loc[in_window.index, "time"]).dt.floor("D").to_numpy()
    boot_bulk = bootstrap_bulk_by_day(mle_data, mle_days, X_MIN_TRUSTED, X_MAX_TRUSTED, p_hat)

    # Long-mode share of contrails with t > X_MIN_TRUSTED, per replicate.
    boot_pi_B = 1 - boot_bulk[:, 0]
    n_degenerate = int(np.sum((boot_bulk[:, 0] < 0.01) | (boot_bulk[:, 0] > 0.99)))

    print(f"=== BULK FIT UNCERTAINTY ({len(boot_bulk)} of {BULK_N_BOOT} day-block replicates converged,"
          f" {len(np.unique(mle_days))} days) ===")
    print(f"{'':>22s} {'estimate':>9s}   {'95% profile (iid)':>19s}   {'95% day-block bootstrap':>23s}   {'sd':>6s}")
    for i, name in enumerate(PARAM_NAMES):
        b_lo, b_hi = np.percentile(boot_bulk[:, i], [2.5, 97.5])
        print(f"{name:>22s} {p_hat[i]:9.4f}   [{prof_ci[i][0]:7.4f}, {prof_ci[i][1]:7.4f}]   "
              f"[{b_lo:9.4f}, {b_hi:9.4f}]     {boot_bulk[:, i].std(ddof=1):6.4f}")
    pi_lo, pi_hi = np.percentile(boot_pi_B, [2.5, 97.5])
    print(f"{'B frac, t > floor':>22s} {mle_pi_B:9.4f}   {'':>19s}   "
          f"[{pi_lo:9.4f}, {pi_hi:9.4f}]     {boot_pi_B.std(ddof=1):6.4f}")
    print(f"Degenerate replicates (a_frac < 0.01 or > 0.99): {n_degenerate}")
    print(f"Corr(a_frac, mean_A) across replicates: {np.corrcoef(boot_bulk[:, 0], boot_bulk[:, 1])[0, 1]:+.2f}")
    print("=================================================================")

    fig, axes = plt.subplots(1, 3, figsize=(16 / 2.54, 5 / 2.54))
    prof_ci_B = (1 - prof_ci[0][1], 1 - prof_ci[0][0])
    panels = [(boot_pi_B * 100, mle_pi_B * 100, prof_ci_B, 100,
               rf"Long-mode share of $t > {X_MIN_TRUSTED:g}$ s / \%"),
              (boot_bulk[:, 1], p_hat[1], prof_ci[1], 1, r"$t_\mathrm{short}$ / s"),
              (boot_bulk[:, 2], p_hat[2], prof_ci[2], 1, r"$t_\mathrm{long}$ / s")]
    for ax, (vals, est, ci, scale, label) in zip(axes, panels):
        ax.hist(vals, bins=40, color='steelblue', alpha=0.7)
        ax.axvline(est, color='k', lw=2, label='Point estimate')
        for v in np.percentile(vals, [2.5, 97.5]):
            ax.axvline(v, color='r', ls='--', lw=1.5)
        if ci is not None:
            for v in ci:
                ax.axvline(v * scale, color='darkorange', ls=':', lw=1.5)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Bootstrap replicates")
    axes[0].plot([], [], 'r--', label='95% day-block')
    axes[0].plot([], [], color='darkorange', ls=':', label='95% profile (iid)')
    axes[0].legend()
    fig.suptitle(f"Bulk fit uncertainty, {SITE}")
    plt.show()

tee.close()
# %%
# ==============================================================================
# CUT-OFF SENSITIVITY — refit the bulk over a grid of (x_min, x_max).
#
#   x_min from the common floor T0 up to T0 + XMIN_SWEEP_SPAN. Below T0 SIRTA
#       is still losing short trails to resolution, and the floor is shared so
#       that both sites describe the same part of the distribution.
#   x_max from XMAX_SWEEP_FRAC of the site's fit limit up to it. The limits
#       (paper/bi_exponential.py) keep COBALT below its 50-55 s excess ahead of
#       the 61 s ceiling; SIRTA shows no excess below its 111 s ceiling
#       (30 observed vs 32 expected beyond 83 s).
#
# The fitted a_frac is the A share of contrails past x_min, so it falls as
# x_min rises even when nothing else changes. For comparison across windows it
# is carried back to the common floor T0 with fraction_above. That only moves
# within the measured range (T0 <= x_min); nothing is extrapolated below T0.
# If the model holds, the long share at T0 and the timescales don't depend on
# the cut-offs, so a trend across the grid is a sign it doesn't.
# ==============================================================================

ONSET_BIN = 0.5  # s
XMIN_SWEEP_SPAN = 3.0  # s above the floor
XMAX_SWEEP_FRAC = (0.8, 1.0)  # of the site's fit limit
N_SWEEP = 7


tee = Tee(TABLES_DIR / "trail_fitting_cutoff_sensitivity.txt")
if result is not None:
    all_lifetimes = raw_data.dropna().to_numpy()
    h, e = np.histogram(all_lifetimes, bins=np.arange(0, 20 + ONSET_BIN, ONSET_BIN))
    onset = e[np.argmax(h) + 1]
    ceiling = all_lifetimes.max()

    if X_MIN_TRUSTED < onset:
        print(f"WARNING: X_MIN_TRUSTED={X_MIN_TRUSTED} s is below the detection onset ({onset} s)")

    xmin_grid = np.linspace(X_MIN_TRUSTED, X_MIN_TRUSTED + XMIN_SWEEP_SPAN, N_SWEEP)
    xmax_grid = np.linspace(*XMAX_SWEEP_FRAC, N_SWEEP) * X_MAX_TRUSTED

    rows = []
    for x_lo in xmin_grid:
        for x_hi in xmax_grid:
            res = fit_window(all_lifetimes, x_lo, x_hi)
            if res is None:
                continue
            f, m_A, m_B = res.x
            rows.append(dict(x_min=x_lo, x_max=x_hi, mean_A=m_A, mean_B=m_B,
                             pi_B=1 - fraction_above(f, m_A, m_B, x_lo, X_MIN_TRUSTED)))
    sweep = pd.DataFrame(rows)

    print(f"=== CUT-OFF SENSITIVITY ({len(sweep)} of {N_SWEEP**2} windows converged) ===")
    print(f"Detection onset {onset:.1f} s, observation ceiling {ceiling:.1f} s")
    print(f"x_min in [{xmin_grid[0]:.1f}, {xmin_grid[-1]:.1f}] s, x_max in [{xmax_grid[0]:.1f}, {xmax_grid[-1]:.1f}] s")
    print(f"{'':>22s} {'default':>8s}   {'sweep median':>12s}   {'sweep range':>19s}   {'half-range':>10s}"
          f"   {'bootstrap sd':>12s}")
    boot_cols = dict(zip(PARAM_NAMES, boot_bulk.T)) | dict(pi_B=boot_pi_B)
    defaults = dict(mean_A=mle_mean_A, mean_B=mle_mean_B, pi_B=mle_pi_B)
    for name, label in [("pi_B", f"B frac, t > {X_MIN_TRUSTED:g} s"), ("mean_A", "mean_A"), ("mean_B", "mean_B")]:
        lo, hi = sweep[name].min(), sweep[name].max()
        print(f"{label:>22s} {defaults[name]:8.4f}   {sweep[name].median():12.4f}   [{lo:8.4f}, {hi:8.4f}]"
              f"   {(hi - lo) / 2:10.4f}   {boot_cols[name].std(ddof=1):12.4f}")
    print("=================================================================")

    fig, axes = plt.subplots(1, 3, figsize=(16 / 2.54, 5 / 2.54), sharex=True, sharey=True,
                             layout="compressed")
    for ax, (name, label) in zip(axes, [("pi_B", rf"Long-mode share of $t > {X_MIN_TRUSTED:g}$ s"),
                                        ("mean_A", r"$t_\mathrm{short}$ / s"),
                                        ("mean_B", r"$t_\mathrm{long}$ / s")]):
        grid = sweep.pivot(index="x_max", columns="x_min", values=name)
        m = ax.pcolormesh(grid.columns, grid.index, grid.values, shading='nearest', cmap='viridis')
        fig.colorbar(m, ax=ax, label=label, pad=0.02)
        ax.plot(X_MIN_TRUSTED, X_MAX_TRUSTED, 'r*')
        ax.set_xlabel(r"$x_\mathrm{min}$ / s")
    axes[0].set_ylabel(r"$x_\mathrm{max}$ / s")
    fig.suptitle(f"Bulk fit cut-off sensitivity, {SITE} (star: default window)")
    plt.show()

tee.close()
# %%
# ==============================================================================
# JOINT FIT — SIRTA and COBALT with shared timescales, separate fractions.
#
# Self-contained: uses neither `df` nor X_MIN_TRUSTED / X_MAX_TRUSTED above.
#
# The premise: mean_A and mean_B are set by the same processes at both sites,
# and only the partitioning between them differs. Windows are FIT_WINDOWS
# (paper/bi_exponential.py): a common 3 s floor, so the two fractions describe
# the same part of the distribution and can be compared directly, and x_max
# of 110 s for SIRTA and 50 s for COBALT (below its 50-55 s excess ahead of
# the 61 s ceiling).
#
# This is the comparison to quote between sites: fitted separately, each
# site's long fraction trades off against its own t_long.
#
# SIRTA's long uncensored tail then pins mean_B for both, which COBALT's short
# window cannot do on its own.
#
# A likelihood-ratio test against separate per-site fits checks the shared
# timescale premise (2 dof). It treats detections as independent, so it
# overstates the evidence against sharing; read it next to the bootstrap.
# ==============================================================================

JOINT_WINDOWS = FIT_WINDOWS
JOINT_N_BOOT = 1000
JOINT_BOOT_SEED = 0


def site_lifetimes(d, x_min, x_max):
    """In-window lifetimes and the calendar day of each, for the day-block bootstrap."""
    lt = d.contrail_lifetime_s
    lt = lt[(lt > x_min) & (lt < x_max)]
    days = pd.to_datetime(d.loc[lt.index, "time"]).dt.floor("D").to_numpy()
    return lt.to_numpy(), days


joint_names = list(JOINT_WINDOWS)
joint_dfs = dict(SIRTA=df_sirta, COBALT=df_cobalt)
joint_data = {s: site_lifetimes(joint_dfs[s], *JOINT_WINDOWS[s]) for s in joint_names}
joint_sites = [(joint_data[s][0], *JOINT_WINDOWS[s]) for s in joint_names]

joint_starts = [[f, f, m_A, m_B] for f, m_A, m_B in p0_candidates]
joint_res = fit_joint(joint_sites, joint_starts)

tee = Tee(TABLES_DIR / "trail_fitting_joint_fit.txt")
if joint_res is not None:
    *joint_fracs, joint_mean_A, joint_mean_B = joint_res.x
    joint_pi_B = [1 - f for f in joint_fracs]  # long share of t > floor

    # Separate per-site fits on the same windows, for the LR test and comparison.
    sep_params = [fit_window(data, x_min, x_max).x for data, x_min, x_max in joint_sites]
    sep_nll = sum(neg_log_likelihood(p, data, x_min, x_max)
                  for p, (data, x_min, x_max) in zip(sep_params, joint_sites))
    lr_stat = 2 * (joint_res.fun - sep_nll)
    lr_p = chi2.sf(lr_stat, 2)

    # Day-block bootstrap: days resampled within each site, all four parameters refit.
    rng = np.random.default_rng(JOINT_BOOT_SEED)
    site_groups = []
    for s in joint_names:
        data, days = joint_data[s]
        site_groups.append([data[days == u] for u in np.unique(days)])
    boot_starts = [list(joint_res.x)] + joint_starts[:2]
    boot_joint = []
    for _ in range(JOINT_N_BOOT):
        rep_sites = []
        for groups, (_, x_min, x_max) in zip(site_groups, joint_sites):
            pick = rng.integers(0, len(groups), size=len(groups))
            rep_sites.append((np.concatenate([groups[i] for i in pick]), x_min, x_max))
        rep = fit_joint(rep_sites, boot_starts)
        if rep is not None:
            boot_joint.append(rep.x)
    boot_joint = np.array(boot_joint)
    boot_joint_pi_B = 1 - boot_joint[:, :len(joint_names)]

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return f"[{lo:8.4f}, {hi:8.4f}]"

    print(f"=== JOINT FIT — shared timescales ({len(boot_joint)} of {JOINT_N_BOOT} day-block replicates converged) ===")
    for s in joint_names:
        data, days = joint_data[s]
        x_min, x_max = JOINT_WINDOWS[s]
        print(f"{s:>7s}: window {x_min:g}-{x_max:g} s, n={len(data)}, {len(np.unique(days))} days")
    print(f"{'':>26s} {'joint':>8s}   {'95% day-block bootstrap':>23s}   {'separate fit (SIRTA  COBALT)':>12s}")
    print(f"{'mean_A (shared)':>26s} {joint_mean_A:8.4f}   {ci(boot_joint[:, -2]):>23s}"
          f"   {'  '.join(f'{p[1]:.4f}' for p in sep_params):>12s}")
    print(f"{'mean_B (shared)':>26s} {joint_mean_B:8.4f}   {ci(boot_joint[:, -1]):>23s}"
          f"   {'  '.join(f'{p[2]:.4f}' for p in sep_params):>12s}")
    for i, s in enumerate(joint_names):
        sep_pi_B = 1 - sep_params[i][0]
        print(f"{s + ' B frac, t > floor':>26s} {joint_pi_B[i]:8.4f}   {ci(boot_joint_pi_B[:, i]):>23s}"
              f"   {sep_pi_B:12.4f}")
    diff = boot_joint_pi_B[:, 1] - boot_joint_pi_B[:, 0]
    print(f"{'COBALT - SIRTA B frac':>26s} {joint_pi_B[1] - joint_pi_B[0]:+8.4f}   {ci(diff):>23s}")
    print(f"Shared vs separate timescales: LR = {lr_stat:.2f}, p = {lr_p:.3f} (2 dof, iid)")
    print("=================================================================")

    fig, axes = plt.subplots(1, 3, figsize=(16 / 2.54, 5.5 / 2.54))
    for ax, s, f, p_sep in zip(axes, joint_names, joint_fracs, sep_params):
        data, _ = joint_data[s]
        x_min, x_max = JOINT_WINDOWS[s]
        x = np.linspace(x_min, x_max, 500)
        for params, style, label in [((f, joint_mean_A, joint_mean_B), 'r-', 'Joint fit'),
                                     (tuple(p_sep), 'k:', 'Separate fit')]:
            ax.plot(x, window_pdf(x, *params, x_min, x_max)[0], style, label=label)
        ax.hist(data, bins=int((x_max - x_min) / RES), range=(x_min, x_max), density=True,
                alpha=0.4, color='gray', label='Observed')
        ax.set_yscale('log')
        ax.set_title(s)
        ax.set_xlabel("Lifetime / s")
        ax.legend()
    axes[0].set_ylabel("Probability density / s$^{-1}$")
    for i, (s, c) in enumerate(zip(joint_names, ['C0', 'C1'])):
        axes[2].hist(boot_joint_pi_B[:, i] * 100, bins=40, color=c, alpha=0.6, label=s)
        axes[2].axvline(joint_pi_B[i] * 100, color=c)
    axes[2].set_xlabel(rf"Long-mode share of $t > {T0:g}$ s / \%")
    axes[2].set_ylabel("Bootstrap replicates")
    axes[2].legend()
    fig.suptitle("Joint fit, shared timescales and separate fractions")
    plt.show()
else:
    print("Joint fit failed: no starting point converged")


tee.close()
# %%
# ==============================================================================
# ISSR SUBSET (ERA5 rhi > 1) — timescales PINNED to the joint fit.
#
# The premise: the same two processes (transient dissipation, and whatever sets
# the long tail) operate in the supersaturated subset, so it shares the joint
# fit's mean_A / mean_B. Only how the subset partitions between the modes is
# free: a 1-parameter fit per site, compared against that site's joint-fit
# fraction. Pinning to the joint timescales (rather than each site's own fit)
# keeps the test consistent with the headline fractions, and avoids COBALT's
# separately-fit t_long, which its short window cannot constrain.
#
# Bootstrap: the subset is resampled with replacement and the fraction refit.
#   BOOTSTRAP_TIMESCALES = False -> timescales and bulk fraction fixed at the
#       joint point estimate: the uncertainty in the partitioning given them.
#   BOOTSTRAP_TIMESCALES = True  -> each replicate takes its timescales and
#       bulk fraction from a joint-fit day-block replicate (boot_joint), so the
#       interval includes the joint fit's own uncertainty and the enrichment
#       is paired per replicate.
# ==============================================================================

N_BOOT = 1000
BOOTSTRAP_TIMESCALES = False
BOOT_SEED = 0


def fit_fraction_only(data, mean_A, mean_B, x_min, x_max):
    """MLE for the mixing fraction alone, with both timescales held fixed."""
    obj = lambda f: neg_log_likelihood([f, mean_A, mean_B], data, x_min, x_max)
    res = minimize_scalar(obj, bounds=(1e-6, 1 - 1e-6), method='bounded')
    return res.x, res.fun, obj


def frac_confidence_interval(obj, f_hat, nll_hat, level=0.95):
    """Profile-likelihood CI on the fraction (1 dof likelihood-ratio interval)."""
    crit = chi2.ppf(level, 1) / 2.0
    root = lambda f: obj(f) - nll_hat - crit
    lo, hi = 1e-6, 1 - 1e-6
    f_lo = brentq(root, lo, f_hat) if root(lo) > 0 else lo
    f_hi = brentq(root, f_hat, hi) if root(hi) > 0 else hi
    return f_lo, f_hi


def bootstrap_issr_persistent(subset, days, x_min, x_max, timescales, bulk_persist,
                              n_boot=N_BOOT, seed=BOOT_SEED):
    """Day-block bootstrap of the subset's persistent share of t > x_min.

    Each replicate resamples the subset's calendar days with replacement and
    takes every lifetime on the drawn days, as for the bulk and joint fits.
    `timescales` is an (n, 2) array of (mean_A, mean_B) and `bulk_persist` an
    (n,) array of the site's bulk persistent share; replicate k uses row
    k % n, so a single row pins them and joint-fit replicates propagate them.
    Returns (persist, bulk_ref).
    """
    rng = np.random.default_rng(seed)
    timescales = np.atleast_2d(timescales)
    bulk_persist = np.atleast_1d(bulk_persist)
    uniq, day_idx = np.unique(days, return_inverse=True)
    by_day = [subset[day_idx == j] for j in range(len(uniq))]
    persist, bulk_ref = [], []
    for k in range(n_boot):
        m_A, m_B = timescales[k % len(timescales)]
        rep = np.concatenate([by_day[j] for j in rng.integers(0, len(uniq), len(uniq))])
        f_rep, _, _ = fit_fraction_only(rep, m_A, m_B, x_min, x_max)
        persist.append(1 - f_rep)
        bulk_ref.append(bulk_persist[k % len(bulk_persist)])
    return np.array(persist), np.array(bulk_ref)


tee = Tee(TABLES_DIR / "trail_fitting_issr_subset.txt")
if joint_res is not None:
    print(f"=== ISSR SUBSET (rhi > 1), TIMESCALES PINNED TO JOINT FIT "
          f"(t_short {joint_mean_A:.3f} s, t_long {joint_mean_B:.3f} s) ===")
    print(f"Bootstrap timescales: {'joint-fit day-block replicates' if BOOTSTRAP_TIMESCALES else 'fixed at joint point estimate'}"
          f" ({N_BOOT} day-block resamples of the subset)")
    fig, axes = plt.subplots(1, 2, figsize=(12 / 2.54, 5.5 / 2.54), layout='constrained')
    for i, (s, ax) in enumerate(zip(joint_names, axes)):
        x_min, x_max = JOINT_WINDOWS[s]
        sub = joint_dfs[s]
        issr, issr_days = site_lifetimes(sub[sub.rhi > 1.0].dropna(subset=["contrail_lifetime_s"]), x_min, x_max)

        f_hat, nll_hat, obj = fit_fraction_only(issr, joint_mean_A, joint_mean_B, x_min, x_max)
        f_lo, f_hi = frac_confidence_interval(obj, f_hat, nll_hat)
        persist, bulk = 1 - f_hat, joint_pi_B[i]

        if BOOTSTRAP_TIMESCALES:
            draws, bulk_draws = boot_joint[:, -2:], boot_joint_pi_B[:, i]
        else:
            draws, bulk_draws = [joint_mean_A, joint_mean_B], bulk
        boot_persist, boot_bulk = bootstrap_issr_persistent(issr, issr_days, x_min, x_max, draws, bulk_draws)
        p_ci = np.percentile(boot_persist, [2.5, 97.5])
        d_ci = np.percentile(boot_persist - boot_bulk, [2.5, 97.5])

        print(f"{s:>7s}: n = {len(issr)} in {x_min:g}-{x_max:g} s")
        print(f"         persistent share  {persist*100:5.1f}%   95% LR [{(1-f_hi)*100:.1f}, {(1-f_lo)*100:.1f}]"
              f"   95% bootstrap [{p_ci[0]*100:.1f}, {p_ci[1]*100:.1f}]   (bulk {bulk*100:.1f}%)")
        print(f"         enrichment        {(persist - bulk)*100:+5.1f} pp  95% bootstrap [{d_ci[0]*100:+.1f}, {d_ci[1]*100:+.1f}]")

        x = np.linspace(x_min, x_max, 400)
        ax.hist(issr, bins=int((x_max - x_min) / RES), range=(x_min, x_max), density=True,
                alpha=0.4, color='gray', label='ISSR detections')
        ax.plot(x, window_pdf(x, f_hat, joint_mean_A, joint_mean_B, x_min, x_max)[0], 'r-',
                label='ISSR fit (fraction only)')
        ax.plot(x, window_pdf(x, joint_fracs[i], joint_mean_A, joint_mean_B, x_min, x_max)[0], 'k:',
                label='Joint bulk fit')
        ax.set_yscale('log')
        ax.set_title(s)
        ax.set_xlabel("Lifetime / s")
    axes[0].set_ylabel("Probability density / s$^{-1}$")
    axes[0].legend()
    fig.suptitle("ISSR subset, timescales pinned to the joint fit")
    plt.show()
    print("=================================================================")


tee.close()
# %%
