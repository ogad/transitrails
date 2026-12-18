"""Physical RHi retrieval with an error interval, scored only where it is narrow.

For each Sentinel-2 case the beta_eff line (refitted leave-one-day-out, as in
sat_retrieval_cv.py) is inverted over a grid of
  - lifetime t - DT_ERR ... t + DT_ERR  (timing error of the lifetime), and
  - engine overall efficiency eta +- ETA_SPREAD around the flight's own
    Poll-Schumann estimate (ETA_COL; sets the mixing-line slope G, for the
    line fit as well as the inversion),
and the interval is the range of RHi over that grid. The central estimate uses
the observed lifetime and the flight's own efficiency. With --model, the
analytical model line is inverted instead of the fitted one. The interval
holds only these two error sources: not the IAGOS RHi error, nor any model
error. Contrails that run off the image are excluded (obs_model_comparison.load_iagos).

A case is "constrained" when its interval is narrower than WIDTH_MAX and does
not reach RHi = 0. That
uses only the lifetime, IAGOS T and p and the training-day line, never the
IAGOS RHi, so scoring the constrained cases is still out of sample.

All lifetimes in the fit window are retrieved, including the IAGOS-
supersaturated cases the line cannot be fitted on.

Baselines on the same constrained cases:
  climatology              median IAGOS RHi of the training days
  constrained climatology  median IAGOS RHi of the training-day cases that
                           are themselves constrained -- a long-lived contrail
                           already says "probably moist", and the retrieval
                           has to beat that, not just the overall median
  ERA5                     rhi_era5
CIs: day-block bootstrap, paired.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
from paper import obs_model_comparison as I
from paper import sat_retrieval_cv as C
from transitrails.day_bootstrap import DayBootstrap

DT_ERR = 2.0  # s, timing error of the lifetime
T_MIN = 0.5  # s, floor for t - DT_ERR
ETA_COL = "efficiency_PS_IAGOS"  # per-flight estimate, 0.29-0.34 in this sample
ETA_SPREAD = 0.03  # +- around it, about the spread of the estimates
N_ETA = 5
WIDTH_MAX = 0.2  # RHi; compare the sample spread of IAGOS RHi, ~0.22
WIDTHS = [0.1, 0.15, 0.2, 0.3, 9.0]  # sensitivity to that choice; 9 = no width limit

# Which lifetime-x line is inverted: "fit" refits the beta_eff line of
# obs_model_comparison.py on the training days; "model" uses the analytical model line
# (obs_model_comparison.refs[0], log t = a log x + b), with nothing fitted to the data.
LINE = "model" if "--model" in sys.argv else "fit"

# Constrained cases retrieved well below a moist IAGOS RHi (0.7-1.0) whose
# Sentinel-2 images show a contrail against an inhomogeneous, cloudy
# background, so the annotated lifetime is probably truncated. Judged by eye
# on 2026-11-30; highlighted in the figure only, not excluded anywhere.
CLOUDY_TRUNCATED = [  # (scene_id, icao24)
    ("L1C_T30TWT_A004453_20180112T111417", "392F34"),
    ("L1C_T33TUN_A032437_20210907T100407", "3C656F"),
    ("L1C_T33TUN_A035769_20220428T101302", "3C656F"),
    ("L1C_T31UDQ_A027290_20220528T105912", "3C656F"),
    ("L1C_T30UXF_A014749_20200102T111435", "3C656F"),
]


def constrained(lo, hi, open_, width):
    """Narrow interval that does not touch RHi = 0. An interval clipped at 0
    is an upper limit -- the lifetime is shorter than the line allows even in
    dry air -- and only looks narrow because of the clipping."""
    return (np.asarray(hi) - np.asarray(lo) < width) & ~np.asarray(open_, bool) & (np.asarray(lo) > 0)


def interval(te, slope, icpt):
    """(central, lo, hi, open) RHi for the cases in te. `open` marks a grid
    point with no solution, so the interval is unbounded on one side."""
    t = te.lifetime.values
    eta = te.eta.values
    central = np.clip(C.invert(te, slope, icpt, eta=eta), 0, None)  # RHi < 0 reported as 0
    grid = []
    for tt in (np.maximum(t - DT_ERR, T_MIN), t, t + DT_ERR):
        for de in np.linspace(-ETA_SPREAD, ETA_SPREAD, N_ETA):
            grid.append(C.invert(te, slope, icpt, eta=eta + de, log_t=np.log10(tt)))
    grid = np.array(grid)
    open_ = ~np.isfinite(grid).all(axis=0)
    lo = np.clip(np.nanmin(grid, axis=0), 0, None)
    hi = np.clip(np.nanmax(grid, axis=0), 0, None)
    return central, lo, hi, open_


def run(d):
    cols = ["central", "lo", "hi", "open", "clim", "beta_eff"] + [f"cclim_{w}" for w in WIDTHS]
    out = pd.DataFrame(index=d.index, columns=cols, dtype=float)
    for day in d.day.unique():
        te, tr = d.day == day, d[d.day != day]
        if LINE == "fit":
            slope, icpt = C.fit_line(tr[tr.in_fit])
        else:
            a, b = I.refs[0]
            slope, icpt = 1 / a, -b / a
        c, lo, hi, op = interval(d[te], slope, icpt)
        out.loc[te, ["central", "lo", "hi", "open"]] = np.column_stack([c, lo, hi, op])
        out.loc[te, "clim"] = np.nanmedian(tr.rhi)
        out.loc[te, "beta_eff"] = slope
        _, lo_tr, hi_tr, op_tr = interval(tr, slope, icpt)
        for w in WIDTHS:
            sel = constrained(lo_tr, hi_tr, op_tr, w)
            out.loc[te, f"cclim_{w}"] = np.nanmedian(tr.rhi[sel]) if sel.any() else np.nan
    out["open"] = out["open"].astype(bool)
    out["width"] = out.hi - out.lo
    return out


def score(d, est, sel, width):
    dd, ee = d[sel], est[sel]
    bs = DayBootstrap(dd.day.values)
    W = bs.W[:, bs.day_index(dd.day.values)]
    rmse = lambda e: np.sqrt((W * e**2).sum(1) / W.sum(1))
    ci = lambda v: (v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5))
    errs = {
        "retrieval": ee.central - dd.rhi,
        "climatology": ee.clim - dd.rhi,
        "constrained climatology": ee[f"cclim_{width}"] - dd.rhi,
        "ERA5": dd.rhi_era5 - dd.rhi,
    }
    R = {k: rmse(v.values) for k, v in errs.items()}
    inside = (dd.rhi >= ee.lo) & (dd.rhi <= ee.hi)
    tol = dd.rhi_iagos_error.fillna(dd.rhi_iagos_error.median())
    inside_tol = (dd.rhi >= ee.lo - tol) & (dd.rhi <= ee.hi + tol)
    row = dict(width_max=width, n=int(sel.sum()), n_days=bs.n_days,
               coverage=inside.mean(), coverage_with_iagos_error=inside_tol.mean(),
               bias=np.median(errs["retrieval"]))
    for k in R:
        row[f"rmse {k}"] = ci(R[k])
    for k in ["climatology", "constrained climatology", "ERA5"]:
        dv = R["retrieval"] - R[k]
        row[f"retrieval - {k}"] = (*ci(dv), np.mean(dv[1:] < 0))
    return row


def fmt(v):
    if isinstance(v, tuple) and len(v) == 3:
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    if isinstance(v, tuple):
        return f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] P(<0)={v[3]:.2f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


if __name__ == "__main__":
    d = C.load_sample(keep_unfittable=True, eta_col=ETA_COL)
    est = run(d)
    print(f"line inverted: {LINE}")
    print(f"{len(d)} cases ({int((~d.in_fit).sum())} IAGOS-supersaturated, retrieved but "
          f"not fitted) on {d.day.nunique()} days; timing error +-{DT_ERR:g} s, "
          f"efficiency {ETA_COL} +-{ETA_SPREAD}")
    print(f"open intervals (no solution somewhere on the grid): {int(est.open.sum())}; "
          f"central estimate missing: {int(est.central.isna().sum())}")
    print("interval width quantiles (10, 25, 50, 75, 90%):",
          np.round(np.nanpercentile(est.width[~est.open], [10, 25, 50, 75, 90]), 2))

    rows = []
    for w in WIDTHS:
        sel = pd.Series(constrained(est.lo, est.hi, est.open, w), index=est.index)
        rows.append(score(d, est, sel, w))
    for r in rows:
        lab = "no width limit (interval clear of 0)" if r["width_max"] > 1 else f"interval width < {r['width_max']}"
        print(f"\n--- constrained: {lab} ---")
        for k, v in r.items():
            if k != "width_max":
                print(f"  {k:36s} {fmt(v)}")

    sel = pd.Series(constrained(est.lo, est.hi, est.open, WIDTH_MAX), index=est.index)
    print(f"retrieved RHi = 0 (lifetime shorter than the line allows in dry air): "
          f"{int((est.central == 0).sum())}; intervals touching 0: {int((est.lo == 0).sum())}")
    print(f"\nconstrained cases (width < {WIDTH_MAX}): lifetime range "
          f"{d.lifetime[sel].min():.1f}-{d.lifetime[sel].max():.1f} s, "
          f"IAGOS RHi {d.rhi[sel].min():.2f}-{d.rhi[sel].max():.2f}, "
          f"retrieved {est.central[sel].min():.2f}-{est.central[sel].max():.2f}")
    print("width vs lifetime (median width by lifetime bin):")
    print(est.width.groupby(pd.cut(d.lifetime, [3, 5, 8, 12, 20, 30])).median().round(2).to_string())

    # --- figure: retrieval and ERA5 against IAGOS, side by side ---
    flag = pd.Series(list(zip(d.scene_id, d.icao24)), index=d.index).isin(CLOUDY_TRUNCATED)
    ring = dict(s=40, facecolors="none", edgecolors="C1", linewidths=0.8, zorder=3)
    r = next(r for r in rows if r["width_max"] == WIDTH_MAX)
    panels = [
        ("Retrieved from lifetime", est.central, "rmse retrieval", True),
        ("ERA5", d.rhi_era5, "rmse ERA5", False),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(16 / 2.54, 9 / 2.54), sharey=True,
                            layout="compressed")  # square panels
    for ax, (title, y, key, bars) in zip(axs, panels):
        for m, kw in [(~sel, dict(color="0.78", ms=1.5, lw=0.4, zorder=1.8,
                                  label="Unconstrained")),
                      (sel, dict(color="k", ms=2, lw=0.5, zorder=2,
                                 label=f"Constrained (width $<$ {WIDTH_MAX})"))]:
            m = m & y.notna()
            yerr = ([(est.central - est.lo)[m].clip(lower=0),
                     (est.hi - est.central)[m].clip(lower=0)] if bars else None)
            ax.errorbar(d.rhi[m], y[m], yerr=yerr, fmt="o", capsize=0, **kw)
        ax.scatter(d.rhi[flag], y[flag], label="Cloudy background, likely truncated", **ring)
        ax.plot([-0.05, 1.2], [-0.05, 1.2], c="C3", lw=0.8)
        for v in (0.0, 1.0):  # dry limit and ice saturation, above the grid
            ax.axhline(v, c="k", lw=0.8, zorder=1.6)  # grid is at 1.5
            ax.axvline(v, c="k", lw=0.8, zorder=1.6)
        ax.text(0.97, 0.07, f"Constrained cases ($n$ = {r['n']}):\nRMSE {r[key][0]:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize="small",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1))
        # limits start just below 0 so the RHi = 0 gridline, and cases
        # retrieved as 0, are not hidden under the frame
        ax.set(xlim=(-0.05, 1.2), ylim=(-0.05, 1.2), aspect="equal", title=title,
               xlabel="RHi (IAGOS)", xticks=np.arange(0, 1.21, 0.2),
               yticks=np.arange(0, 1.21, 0.2))
    axs[0].set_ylabel("Estimated RHi")
    h, l = axs[0].get_legend_handles_labels()
    order = [l.index("Unconstrained"), l.index(f"Constrained (width $<$ {WIDTH_MAX})"),
             l.index("Cloudy background, likely truncated")]
    axs[0].legend([h[i] for i in order], [l[i] for i in order], loc="upper left",
                  fontsize="small")
    for ax, ch in zip(axs, "ab"):
        ax.set_title(f"({ch})", loc="left", fontsize="small")
    fig.savefig(HERE / ("output/fig_sat_retrieval_interval.pdf" if LINE == "fit"
                        else "output/fig_sat_retrieval_interval_model.pdf"))
