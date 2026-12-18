"""Cross-validated RHi retrieval from Sentinel-2 contrail lifetimes, against IAGOS.

The retrieval in obs_model_comparison.py inverts the beta_eff line fitted to the same
cases it is then scored on. Here every fitted quantity is refitted without the
case being predicted. The test is leave-one-day-out: cases on the same UTC
sensing day share weather (and sometimes a flight), so a day is held out
whole.

Sample: the Sentinel-2 cases of the beta_eff fit in obs_model_comparison.py (IAGOS T, p
and RHi; dry-advection lifetimes; FIT_T_MIN-FIT_T_MAX; finite dT_subl, x > 0,
so no IAGOS-supersaturated cases).

Estimates of each held-out case's RHi, all fitted on the other days:
  climatology     median IAGOS RHi of the training days
  ERA5            rhi_era5 (nothing fitted)
  physical        inversion of the training-day beta_eff line (as obs_model_comparison.py)
  regression      OLS of RHi on (log t, T, p, log t x T): the most a simple
                  statistical model extracts, a benchmark for the physical one
  ERA5 + X        inverse-error-variance mean of ERA5 and X, weights from the
                  training days (the rule of fig_residual_plot). ERA5 +
                  climatology is the control: shrinking ERA5 towards the mean
                  reduces its error with no lifetime information at all.

Scores: RMSE and median |error| against IAGOS RHi; skill = 1 - MSE / MSE of
climatology. CIs: day-block bootstrap (transitrails.day_bootstrap), paired
across methods.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress, spearmanr

HERE = Path(__file__).parent
from paper import obs_model_comparison as I
from paper import model_helpers as H
from transitrails.day_bootstrap import DayBootstrap

p_i0 = I.p_i_0_murphy_koop


def load_sample(keep_unfittable=False, eta_col=None):
    """Cases of the beta_eff fit. With keep_unfittable, also the cases in the
    lifetime window that the fit cannot use (IAGOS supersaturated), flagged
    in_fit=False: a retrieval does not know the IAGOS RHi, so it must be
    scored on them too. eta_col names a per-case efficiency column for the
    mixing-line slope (stored as `eta`); default: obs_model_comparison.ETA for all."""
    df = I.load_iagos().rename(
        columns={"air_temperature_iagos": "t", "rhi_iagos": "rhi", "air_pressure": "pressure"}
    )  # air_pressure is already in Pa
    if eta_col is None:
        df["eta"] = I.ETA
    else:
        n_bad = int(df[eta_col].isna().sum())
        df["eta"] = df[eta_col].fillna(df[eta_col].median())
        if n_bad:
            print(f"{n_bad} cases without {eta_col}: given its median")
    df["dt_subl"] = H.dT_threshold(df.t, df.rhi, G=I.G_slope(df.pressure, eta=df.eta))
    df["u_obs"] = I.u_obs(
        tau_thresh=I.TAU_THRESH, p=df.pressure.values, T_a=df.t.values, RHi_a=df.rhi.values,
        G=None, beta=I.BETA, u_floor=0.0001, ei=I.EI_H2O, eta=I.ETA, q_ext=I.Q_EXT,
    )
    df["x"] = df.pressure / p_i0(df.t) / (p_i0(df.t + df.dt_subl) / p_i0(df.t) - df.rhi)
    window = df.log_t_obs.between(np.log10(I.FIT_T_MIN), np.log10(I.FIT_T_MAX))
    ok = np.isfinite(np.log10(df.dt_subl)) & (df.x > 0) & df.u_obs.notnull()
    print(f"{len(df)} Sentinel-2 lifetimes with IAGOS met; {int(window.sum())} in "
          f"{I.FIT_T_MIN:g}-{I.FIT_T_MAX:g} s, of which {int((window & ~ok).sum())} dropped "
          f"(IAGOS supersaturated: no dT_subl)")
    d = df[window & (ok | keep_unfittable)].copy()
    d["in_fit"] = ok[d.index]
    with np.errstate(invalid="ignore", divide="ignore"):
        d["xc"] = np.log10(d.x) + 0.8 * np.log10(d.u_obs)
    d["day"] = pd.to_datetime(d.sensing_time, format="ISO8601").dt.tz_localize(None).dt.normalize()
    return d


def fit_line(tr):
    """beta_eff line of obs_model_comparison.py: OLS of the centred x-coordinate on log t."""
    med_x = np.nanmedian(tr.xc)
    r = linregress(tr.log_t_obs, tr.xc - med_x)
    return r.slope, r.intercept + med_x


def invert(te, slope, icpt, eta=I.ETA, log_t=None):
    """RHi from the beta_eff line. eta sets the mixing-line slope G of this
    aircraft; log_t overrides the observed lifetime (for error bounds)."""
    Gv = I.G_slope(te.pressure.values, eta=eta)
    log_t = te.log_t_obs.values if log_t is None else log_t
    log_dT, _ = I.invert_y(slope * log_t + icpt, te.pressure.values,
                           te.t.values, tau_thresh=I.TAU_THRESH, G=Gv, q_ext=I.Q_EXT)
    dT = 10**log_dT
    return (p_i0(te.t.values + dT) - Gv * dT) / p_i0(te.t.values)


def design(q):
    return np.column_stack([np.ones(len(q)), q.log_t_obs, q.t - 215, q.pressure / 1e4,
                            q.log_t_obs * (q.t - 215)])


def combine(a, va, b, vb):
    return (a / va + b / vb) / (1 / va + 1 / vb)


def cross_validate(d):
    out = pd.DataFrame(index=d.index, columns=[
        "climatology", "ERA5", "physical", "regression",
        "ERA5 + climatology", "ERA5 + physical", "ERA5 + regression", "beta_eff"], dtype=float)
    out["ERA5"] = d.rhi_era5
    for day in d.day.unique():
        te, tr = d.day == day, d[d.day != day]
        clim = np.nanmedian(tr.rhi)
        slope, icpt = fit_line(tr)
        b = np.linalg.lstsq(design(tr), tr.rhi.values, rcond=None)[0]
        # training-day error variances for the combination weights
        phys_tr = invert(tr, slope, icpt)
        good = np.isfinite(phys_tr) & (phys_tr > 0)
        v = {
            "ERA5": np.var((tr.rhi_era5 - tr.rhi).values[good]),
            "climatology": np.var((clim - tr.rhi).values[good]),
            "physical": np.var(phys_tr[good] - tr.rhi.values[good]),
            "regression": np.var((design(tr) @ b - tr.rhi.values)[good]),
        }
        pred = {
            "climatology": np.full(te.sum(), clim),
            "physical": invert(d[te], slope, icpt),
            "regression": design(d[te]) @ b,
        }
        for k, p in pred.items():
            out.loc[te, k] = p
            out.loc[te, f"ERA5 + {k}"] = combine(p, v[k], d.rhi_era5[te].values, v["ERA5"])
        out.loc[te, "beta_eff"] = slope
    return out


def scores(d, est, methods, n_boot_seed=0):
    bs = DayBootstrap(d.day.values)
    W = bs.W[:, bs.day_index(d.day.values)]  # (B+1, n); row 0 = full sample

    def mse(e):
        return (W * e**2).sum(1) / W.sum(1)

    def medae(e):
        a = np.abs(e); o = np.argsort(a); Wo = W[:, o]
        c = np.cumsum(Wo, 1) / Wo.sum(1, keepdims=True)
        return a[o][np.argmax(c >= 0.5, axis=1)]

    ci = lambda v: (v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5))
    err = {m: (est[m] - d.rhi).values for m in methods}
    M = {m: mse(err[m]) for m in methods}
    rows = []
    for m in methods:
        rmse, sk, mae = ci(np.sqrt(M[m])), ci(1 - M[m] / M["climatology"]), ci(medae(err[m]))
        rows.append(dict(method=m, rmse=rmse[0], rmse_lo=rmse[1], rmse_hi=rmse[2],
                         skill=sk[0], skill_lo=sk[1], skill_hi=sk[2],
                         medae=mae[0], medae_lo=mae[1], medae_hi=mae[2],
                         spearman=spearmanr(est[m], d.rhi)[0] if m != "climatology" else np.nan))
    pairs = [("physical", "climatology"), ("regression", "climatology"),
             ("physical", "ERA5"), ("ERA5 + climatology", "ERA5"),
             ("ERA5 + physical", "ERA5 + climatology"),
             ("ERA5 + regression", "ERA5 + climatology")]
    diffs = [dict(a=a, b=b, **dict(zip(["d_mse", "lo", "hi"], ci(M[a] - M[b]))),
                  p_better=np.mean(M[a][1:] < M[b][1:])) for a, b in pairs]
    return pd.DataFrame(rows).set_index("method"), pd.DataFrame(diffs)


if __name__ == "__main__":
    d = load_sample()
    est = cross_validate(d)

    # in-sample physical retrieval, for the cost of fitting on the scored cases
    s_all, i_all = fit_line(d)
    est["physical (in-sample)"] = invert(d, s_all, i_all)

    failed = ~(est.physical > 0) | ~np.isfinite(est.physical)
    print(f"{len(d)} cases on {d.day.nunique()} days; physical inversion fails "
          f"(inferred RHi <= 0) for {int(failed.sum())}, scored on the remaining "
          f"{int((~failed).sum())}")
    print(f"beta_eff: all days {s_all:.3f}; leave-one-day-out range "
          f"{est.beta_eff.min():.3f}-{est.beta_eff.max():.3f}")
    d, est = d[~failed], est[~failed]

    methods = ["climatology", "ERA5", "physical (in-sample)", "physical", "regression",
               "ERA5 + climatology", "ERA5 + physical", "ERA5 + regression"]
    tab, diffs = scores(d, est, methods)
    pd.set_option("display.width", 200)
    print("\nLeave-one-day-out scores against IAGOS RHi (95% day-block CI):")
    print(tab.round(3).to_string())
    print("\nPaired MSE differences, a - b (negative: a better):")
    print(diffs.round(4).to_string(index=False))
    tab.to_csv(HERE / "output/sat_retrieval_cv_scores.csv")
    diffs.to_csv(HERE / "output/sat_retrieval_cv_differences.csv", index=False)

    # --- figure: held-out estimates against IAGOS ---
    clim_rmse = tab.loc["climatology", "rmse"]
    panels = [("ERA5", "ERA5"),
              ("physical", r"Physical inversion ($\beta_\mathrm{eff}$ line)"),
              ("regression", r"Regression on $\log t$, $T$, $p$")]
    fig, axs = plt.subplots(1, 3, figsize=(16 / 2.54, 6.2 / 2.54), sharey=True)
    for ax, (m, title) in zip(axs, panels):
        ax.scatter(d.rhi, est[m], s=5, c="k", linewidths=0)
        ax.plot([0, 1.2], [0, 1.2], c="C3", lw=0.8, label="1:1")
        ax.axhline(d.rhi.median(), c="C0", lw=0.8, ls="--", label="Median IAGOS RHi")
        r = tab.loc[m]
        ax.text(0.97, 0.03,
                f"RMSE {r.rmse:.2f} [{r.rmse_lo:.2f}, {r.rmse_hi:.2f}]\n"
                f"Climatology {clim_rmse:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize="small",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        ax.set(xlim=(0, 1.2), ylim=(0, 1.2), aspect="equal", title=title,
               xlabel="RHi (IAGOS)", xticks=np.arange(0, 1.21, 0.4),
               yticks=np.arange(0, 1.21, 0.4))
    axs[0].set_ylabel("Estimated RHi (held-out day)")
    axs[0].legend(loc="upper left", fontsize="small")
    for ax, ch in zip(axs, "abc"):
        ax.set_title(f"({ch})", loc="left", fontsize="small")
    fig.savefig(HERE / "output/fig_sat_retrieval_cv.pdf")
