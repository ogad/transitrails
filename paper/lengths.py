# %%
from transitrails.paths import OUTPUT_DIR
from matplotlib.pylab import f
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects  # white outline on the panel (c) labels
from pathlib import Path
import numpy as np

import xarray as xr
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera import get_number_of_images
from transitrails.camera.daylight import ANALYSIS_WINDOW, MIN_SUN_ELEVATION_DEG, in_analysis

from paper.tsubl_heatmap import contrail_forms, sublimation_time
from paper.bi_exponential import FIT_WINDOWS, fit_joint, in_window, window_pdf

# df = pd.read_parquet(OUTPUT_DIR / "measured_detections_sirta_xarray.pq")

cobalt_dfs = []
for cam in ["3-7", "5-1", "5-3", "5-4"]:
    df = pd.read_parquet(
        OUTPUT_DIR
        / f"measured_detections_cobalt_{cam}_xarray.pq"
    )

    # df_met = pd.read_parquet(OUTPUT_DIR / "detection_meteorology_sirta_xarray.pq")
    df_met = pd.read_parquet(
        OUTPUT_DIR
        / f"detection_meteorology_cobalt_{cam}_xarray.pq"
    )
    df = df.merge(df_met, on=["icao", "time"], how="left", suffixes=("", "_met"))

    df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
    df["p_i_sat"] = p_i_0_murphy_koop(df.t)
    df["rhi"] = df.p_wv / df.p_i_sat
    df["source"] = f"COBALT_{cam}"
    df["camera"] = cam
    cobalt_dfs.append(df)
df = pd.concat(cobalt_dfs, ignore_index=True)
# Daylight only (see transitrails.camera.daylight)
df = df[in_analysis(df.time, df.camera)].reset_index(drop=True)


df_sirta = pd.read_parquet(
    OUTPUT_DIR / "measured_detections_sirta_xarray.pq"
)
# df_sirta = pd.read_parquet(OUTPUT_DIR / "measured_detections_cobalt_xarray.pq")

df_met = pd.read_parquet(
    OUTPUT_DIR
    / "detection_meteorology_sirta_xarray.pq"
)
# df_met = pd.read_parquet(OUTPUT_DIR / "detection_meteorology_cobalt_xarray.pq")
df_sirta = df_sirta.merge(
    df_met, on=["icao", "time"], how="left", suffixes=("", "_met")
)

df_sirta["p_wv"] = (
    df_sirta.pressure * df_sirta.q / (0.622 + (1 - 0.622) * df_sirta.q) * 100
)
df_sirta["p_i_sat"] = p_i_0_murphy_koop(df_sirta.t)
df_sirta["rhi"] = df_sirta.p_wv / df_sirta.p_i_sat
df_sirta["source"] = "SIRTA"
df_sirta = df_sirta[in_analysis(df_sirta.time, "srf02-01")].reset_index(drop=True)


df['tsubl'] = sublimation_time(df.t, df.rhi, df.pressure*100)
df_sirta['tsubl'] = sublimation_time(df_sirta.t, df_sirta.rhi, df_sirta.pressure*100)

# Detection attempts (one per image), in daylight, as the denominator of the
# "% of attempts" weights
n_cobalt_dets = get_number_of_images("COBALT", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)
n_sirta_dets = get_number_of_images("srf02-01", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)
df_sirta["weight"] = 100 / n_sirta_dets
df["weight"] = 100 / n_cobalt_dets

df = pd.concat([df, df_sirta], ignore_index=True)

# Bi-exponential fits above the common 3 s floor (paper/bi_exponential.py), with
# timescales shared between the sites and a long-mode fraction per site, so the
# fractions are comparable. The curves are drawn only over each site's fit
# window: below the floor the cameras carry no information, so the
# exponentials are not extrapolated.
SITES = ["COBALT", "SIRTA"]
joint = fit_joint([
    (in_window(df.contrail_lifetime_s[df.source.str.startswith(site)].dropna(), *FIT_WINDOWS[site]),
     *FIT_WINDOWS[site])
    for site in SITES
])
*joint_fracs, t_short, t_long = joint.x
FITS = {site: (f, t_short, t_long) for site, f in zip(SITES, joint_fracs)}
print(f"Joint fit: t_short = {t_short:.2f} s, t_long = {t_long:.2f} s")
for site, f in zip(SITES, joint_fracs):
    print(f"  {site}: window {FIT_WINDOWS[site][0]:g}-{FIT_WINDOWS[site][1]:g} s, "
          f"long share of t > floor = {1 - f:.3f}")


# Lifetime bins with an edge at the 3 s floor, so the first fitted bin starts
# where the fit does instead of straddling it.
LIFETIME_BINS = np.arange(0, 121, 3.0)


def plot_fit(ax, site, color, bin_width):
    """Overlay a site's fit, scaled to its in-window detections in a weighted histogram."""
    x_min, x_max = FIT_WINDOWS[site]
    in_win = df.source.str.startswith(site) & df.contrail_lifetime_s.between(
        x_min, x_max, inclusive="neither"
    )
    scale = df.loc[in_win, "weight"].sum() * bin_width
    t = np.linspace(x_min, x_max, 500)
    total, transient, long_lived = window_pdf(t, *FITS[site], x_min, x_max)
    ax.plot(t, scale * total, color=color, ls="-", lw=1.0, alpha=0.7, label=f"{site} combined fit")
    ax.plot(t, scale * transient, color=color, ls=":", lw=0.5, alpha=0.7,
            label=f"{site} short mode")
    ax.plot(t, scale * long_lived, color=color, ls="--", lw=0.5, alpha=0.7,
            label=f"{site} long mode")


# %%
# from arguslib.aircraft import AutomaticADSBAircraftInterface

# aci = AutomaticADSBAircraftInterface.from_campaign("SIRTA", 'srf02-01')

# speeds = {}
# for idx, row in df.iterrows():
#     aci.load_flight_data(row["time"].to_pydatetime())
#     data = aci.fleet.aircraft[row['icao']].get_current(row['time'].to_pydatetime())
#     gs = data['gs']  # in knots
#     gs_m_s = gs * 0.514444  # convert to m/s
#     speeds[idx] = gs_m_s

# df['ground_speed_m_s'] = pd.Series(speeds)
# df['contrail_length_km'] = df['contrail_lifetime_s'] * df['ground_speed_m_s'] / 1000.0
# %%

fig, (ax_px, ax_km, ax_lt) = plt.subplots(
    3, 1, figsize=(12 / 2.54, 14.4 / 2.54), constrained_layout=True
)

df[df.source.str.startswith("COBALT")].contrail_length_px.plot.hist(
    ax=ax_px,
    bins=np.linspace(12, 960, 40),
    alpha=0.5,
    weights=df[df.source.str.startswith("COBALT")].weight,
)
df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].contrail_length_px.plot.hist(
    ax=ax_px,
    bins=np.linspace(12, 960, 40),
    histtype="step",
    color="C0",
    weights=df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].weight,
)
df[df.source == "SIRTA"].contrail_length_px.plot.hist(
    ax=ax_px,
    bins=np.linspace(12, 960, 40),
    alpha=0.5,
    weights=df[df.source == "SIRTA"].weight,
)
df[(df.rhi > 1.0) & (df.source == "SIRTA")].contrail_length_px.plot.hist(
    ax=ax_px,
    bins=np.linspace(12, 960, 40),
    histtype="step",
    color="C1",
    weights=df[(df.rhi > 1.0) & (df.source == "SIRTA")].weight,
)
# ax_px.set_xscale("log")
ax_px.set_yscale("log")
ax_px.set_xlabel("Length (px)")
ax_px.set_ylabel("Percentage of flights")
ax_px.axvline(12, color="k", ls="--", lw=1)
ax_px.set_xlim(0, None)

df[df.source.str.startswith("COBALT")].contrail_length_km.plot.hist(
    bins=np.linspace(0.0, 25, 51),
    ax=ax_km,
    alpha=0.5,
    weights=df[df.source.str.startswith("COBALT")].weight,
)
df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].contrail_length_km.plot.hist(
    bins=np.linspace(0.0, 25, 51),
    ax=ax_km,
    histtype="step",
    color="C0",
    weights=df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].weight,
)
df[df.source == "SIRTA"].contrail_length_km.plot.hist(
    bins=np.linspace(0.0, 25, 51),
    ax=ax_km,
    alpha=0.5,
    weights=df[df.source == "SIRTA"].weight,
)
df[(df.rhi > 1.0) & (df.source == "SIRTA")].contrail_length_km.plot.hist(
    bins=np.linspace(0.0, 25, 51),
    ax=ax_km,
    histtype="step",
    color="C1",
    weights=df[(df.rhi > 1.0) & (df.source == "SIRTA")].weight,
)
ax_km.set_yscale("log")
ax_km.set_xlabel("Length (km)")
ax_km.set_ylabel("Percentage of flights")
ax_km.set_xlim(0, None)

# df.contrail_lifetime_s.plot.hist(bins=np.logspace(0.3, 2.1, 37), ax=ax_lt)
df[df.source.str.startswith("COBALT")].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax_lt,
    alpha=0.5,
    label="COBALT",
    weights=df[df.source.str.startswith("COBALT")].weight,
)
df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax_lt,
    histtype="step",
    color="C0",
    label="ERA5 RHi $>$ 100\%",
    weights=df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].weight,
)
df[df.source == "SIRTA"].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax_lt,
    alpha=0.5,
    label="SIRTA",
    weights=df[df.source == "SIRTA"].weight,
)
df[(df.rhi > 1.0) & (df.source == "SIRTA")].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax_lt,
    histtype="step",
    color="C1",
    label="ERA5 RHi $>$ 100\%",
    weights=df[(df.rhi > 1.0) & (df.source == "SIRTA")].weight,
)
ax_lt.set_yscale("log")
# ax_lt.set_xscale("log")
ax_lt.set_xlabel("Lifetime (s)")
ax_lt.set_ylabel("Percentage of flights")
ax_lt.set_xlim(0, None)

bin_width = np.diff(LIFETIME_BINS)[0]
for i, source in enumerate(SITES):
    plot_fit(ax_lt, source, f"C{i}", bin_width)
ax_lt.set_ylim(1e-3, 10)
fig.legend(*ax_lt.get_legend_handles_labels(), fontsize="x-small", ncols=3, loc="outside lower center")


ax_px.set_title("(a)", loc="left", fontsize="small")
ax_km.set_title("(b)", loc="left", fontsize="small")
ax_lt.set_title("(c)", loc="left", fontsize="small")
fig.savefig("paper/output/fig07.pdf")
#
# %%reprod panel c for a presentation

fig, ax = plt.subplots(figsize=(3, 1.5), constrained_layout=True)

df[df.source.str.startswith("COBALT")].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax,
    alpha=0.5,
    label="COBALT",
    weights=df[df.source.str.startswith("COBALT")].weight,
)
# df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].contrail_lifetime_s.plot.hist(
#     bins=LIFETIME_BINS,
#     ax=ax,
#     histtype="step",
#     color="C0",
#     label="ERA5 RHi $>$ 100\%",
#     weights=df[(df.rhi > 1.0) & (df.source.str.startswith("COBALT"))].weight,
# )
df[df.source == "SIRTA"].contrail_lifetime_s.plot.hist(
    bins=LIFETIME_BINS,
    ax=ax,
    alpha=0.5,
    label="SIRTA",
    weights=df[df.source == "SIRTA"].weight,
)
# df[(df.rhi > 1.0) & (df.source == "SIRTA")].contrail_lifetime_s.plot.hist(
#     bins=LIFETIME_BINS,
#     ax=ax,
#     histtype="step",
#     color="C1",
#     label="ERA5 RHi $>$ 100\%",
#     weights=df[(df.rhi > 1.0) & (df.source == "SIRTA")].weight,
# )
ax.set_yscale("log")
# ax.set_xscale("log")
ax.set_xlabel("Lifetime (s)")
ax.set_ylabel("Percentage of flights")
ax.set_xlim(0, None)


bin_width = np.diff(LIFETIME_BINS)[0]
for i, source in enumerate(SITES):
    plot_fit(ax, source, f"C{i}", bin_width)
ax.set_ylim(1e-3, 10)

# %% lifetime histogram split by modelled sublimation time

# tsubl is NaN where RHi >= 1 (no sublimation -> effectively infinite) and where
# the SAC fails; treat the former as long-lived, drop the latter.
tsubl_eff = df.tsubl.where(~(df.tsubl.isna() & (df.rhi >= 1.0)), np.inf)
short = tsubl_eff < 30
long = tsubl_eff >= 30

fig, (ax_cf, ax, ax_pss) = plt.subplots(
    3, 1, figsize=(8.3 / 2.54, 14 / 2.54), height_ratios=[1, 1, 1.1],
    constrained_layout=True,
)
ax.sharex(ax_cf)

bins = LIFETIME_BINS
bin_width = bins[1] - bins[0]

# (a) t_subl for the counterfactual meteorology (as in paper/tsubl_heatmap.py)
for i, source in enumerate(["COBALT", "SIRTA"]):
    df_cf = pd.read_parquet(
        OUTPUT_DIR
        / f"counterfactual_meteorology_{source.lower()}.pq"
    )
    t_cf = df_cf["date"] if "date" in df_cf.columns else df_cf["time"]  # SIRTA uses "date"
    df_cf = df_cf[in_analysis(t_cf, df_cf.camera)].reset_index(drop=True)
    p_wv = df_cf.pressure * df_cf.q / (0.622 + (1 - 0.622) * df_cf.q) * 100
    rhi_cf = p_wv / p_i_0_murphy_koop(df_cf.t)
    tsubl_cf = pd.Series(
        sublimation_time(df_cf.t.values, rhi_cf.values, df_cf.pressure.values * 100)
    )
    # Three disjoint shares: no SAC (any RHi), SAC and ice-supersaturated (no
    # finite t_subl), and the histogrammed rest
    sac_cf = contrail_forms(df_cf.t.values, rhi_cf.values, df_cf.pressure.values * 100)
    pct_persist = 100 * (sac_cf & (rhi_cf >= 1.0)).mean()
    pct_no_sac = 100 * (~sac_cf).mean()
    print(f"{source}: counterfactual no SAC {pct_no_sac:.1f}%, SAC and RHi >= 100% {pct_persist:.1f}%, "
          f"RHi >= 100% (any SAC) {100 * (rhi_cf >= 1.0).mean():.1f}%")
    valid = tsubl_cf.dropna()
    print(f"{source}: counterfactual t_subl > {bins[-1]:g} s: "
          f"{100 * (valid > bins[-1]).sum() / len(tsubl_cf):.1f}%")
    ax_cf.hist(
        valid,
        bins=bins,
        weights=np.full(len(valid), 100 / len(tsubl_cf)),
        color=f"C{i}",
        alpha=0.5,
        label=f"{source} (no SAC: {pct_no_sac:.0f}\\%, "
        f"SAC and RHi $\\geq$ 100\\%: {pct_persist:.0f}\\%)",
    )
ax_cf.axvline(30, color="k", ls="--", lw=1, label="Counterfactual $t_\\text{subl} = \\text{30~s}$")
ax_cf.set_yscale("log")
ax_cf.set_ylim(5e-2, 15)
ax_cf.tick_params(labelbottom=True)
ax_cf.set_xlabel(r"Counterfactual $t_\mathrm{subl}$ (s)")
ax_cf.set_ylabel("Percentage of flights")
ax_cf.legend(fontsize="x-small", loc="upper right")
ax_cf.set_title("(a)", loc="left", fontsize="small")
ax.set_title("(b)", loc="left", fontsize="small")

# (b) observed lifetimes split by modelled t_subl

for i, source in enumerate(["COBALT", "SIRTA"]):
    is_src = df.source.str.startswith(source)
    for sel, kw, lab in [
        (short, dict(alpha=0.5), r"$t_\mathrm{subl} < 30$ s"),
        (long, dict(histtype="step"), r"$t_\mathrm{subl} \geq 30$ s"),
    ]:
        m = is_src & sel
        ax.hist(
            df.loc[m, "contrail_lifetime_s"],
            bins=bins,
            weights=df.loc[m, "weight"],
            color=f"C{i}",
            label=f"{source} {lab}",
            **kw,
        )

    # Fits as in fig07 (c), scaled to all observations of this source
    plot_fit(ax, source, f"C{i}", bin_width)

ax.set_yscale("log")
ax.set_xlabel("Observed lifetime (s)")
ax.set_ylabel("Percentage of flights")
ax.set_xlim(0, None)
ax.set_ylim(1e-3, 10)
ax.legend(fontsize="x-small", ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.legend(fontsize="x-small", ncol=2, loc="upper right")

# (c) Skill of each predictor at separating the two modes, over all thresholds
# (paper/tsubl_mode_split.py). Peirce skill score PSS = H - F, against
# the share of contrails classed long-lived. A perfect predictor follows the
# tent peaking at 1 where that share equals the long-mode share.
curves = pd.read_parquet(Path(__file__).parent / "cache/tsubl_skill_curves.pq")
# Best thresholds with the range not significantly worse (paired day-block bootstrap)
best_thr = pd.read_parquet(Path(__file__).parent / "cache/tsubl_best_thresholds.pq").set_index(["site", "predictor"])
# Label placement for the best thresholds, chosen to keep the labels off the
# curves and each other: t_subl labels next to their points (offset in points),
# RHi labels in the clear space under the curves (data coordinates) with a leader line
LABEL_POS = {
    ("COBALT", "tsubl"): dict(xytext=(0, 5), textcoords="offset points", ha="center", va="bottom"),
    ("SIRTA", "tsubl"): dict(xytext=(-5, 3), textcoords="offset points", ha="right", va="bottom"),
    ("COBALT", "rhi"): dict(xytext=(62, 0.42), textcoords="data", ha="center", va="center"),
    ("SIRTA", "rhi"): dict(xytext=(37, 0.42), textcoords="data", ha="center", va="center"),
}
for i, source in enumerate(SITES):
    c_site = curves[curves.site == source]
    base = c_site[c_site.predictor == "tsubl"].base.iloc[0]  # long-mode share
    q_tent = np.array([0, base, 1])
    ax_pss.plot(100 * q_tent, [0, 1, 0], color=f"C{i}", lw=0.5, ls=":")
    for pred, ls in (("tsubl", "-"), ("rhi", "--")):
        c = c_site[c_site.predictor == pred].sort_values("q")
        q = np.r_[0, c.q, 1]
        ax_pss.plot(100 * q, np.r_[0, c.pss, 0], color=f"C{i}", ls=ls, lw=1.0)
        # Best threshold (chosen in-sample) and the range of thresholds not
        # significantly worse, highlighted on the curve and as a horizontal bar
        rng = best_thr.loc[(source, pred)]
        # The range ends halfway to the first excluded threshold on each side, as
        # the boundary lies somewhere in that gap (q falls as the threshold rises)
        ct = c.sort_values("threshold").reset_index(drop=True)
        b = ct.loc[np.isclose(ct.threshold, rng.best)].iloc[0]
        i_lo = ct.index[np.isclose(ct.threshold, rng.lo)][0]
        i_hi = ct.index[np.isclose(ct.threshold, rng.hi)][0]
        half = lambda j, k: (ct.loc[[j, k], ["q", "pss"]].mean() if k in ct.index else ct.loc[j, ["q", "pss"]])
        end_hi_q, end_lo_q = half(i_hi, i_hi + 1), half(i_lo, i_lo - 1)  # small-q end, large-q end
        q_lo, q_hi = end_hi_q.q, end_lo_q.q
        seg = pd.concat([end_hi_q.to_frame().T, ct.loc[i_lo:i_hi, ["q", "pss"]], end_lo_q.to_frame().T]
                        ).sort_values("q")
        ax_pss.plot(100 * seg.q, seg.pss, color=f"C{i}", lw=3, alpha=0.4, solid_capstyle="round", zorder=1)
        ax_pss.errorbar(100 * b.q, b.pss, xerr=[[100 * (b.q - q_lo)], [100 * (q_hi - b.q)]], fmt="o", ms=2,
                        color=f"C{i}", capsize=2, elinewidth=1, zorder=3)
        if pred == "tsubl":
            label = rf"{rng.best:g} s ({rng.lo:g}--{rng.hi:g} s)"
        else:
            label = rf"{100 * rng.best:g}\,\% ({100 * rng.lo:g}--{100 * rng.hi:g}\,\%)"
        pos = LABEL_POS[(source, pred)]
        leader = dict(arrowprops=dict(arrowstyle="-", lw=0.4, color=f"C{i}", shrinkA=1, shrinkB=3)) \
            if pos["textcoords"] == "data" else {}
        ax_pss.annotate(label, (100 * b.q, b.pss), color=f"C{i}", fontsize="small", **pos, **leader,
                        path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=1, foreground="white")])
    # Reference splits, without error bars (their intervals are in the table)
    for pred, th, marker in (("tsubl", 30.0, "s"), ("rhi", 1.0, "^")):
        r = c_site[(c_site.predictor == pred) & (c_site.threshold == th)].iloc[0]
        ax_pss.plot(100 * r.q, r.pss, marker, ms=3.5, mfc="white", color=f"C{i}", zorder=5)
proxy = dict(color="k", lw=1.0)
ax_pss.legend(
    handles=[
        plt.Line2D([], [], ls="-", **proxy, label=r"$t_\mathrm{subl}$ threshold"),
        plt.Line2D([], [], ls="--", **proxy, label="RHi threshold"),
        plt.Line2D([], [], ls=":", color="k", lw=0.5, label="Perfect separation"),
        plt.Line2D([], [], ls="", marker="s", ms=3.5, mfc="white", color="k",
                   label=r"$t_\mathrm{subl} = 30$ s"),
        plt.Line2D([], [], ls="", marker="^", ms=3.5, mfc="white", color="k",
                   label=r"RHi $= 100$\,\% (ISSR)"),
        plt.Line2D([], [], ls="-", lw=1, marker="o", ms=2, color="k",
                   label="Best threshold (range)"),
    ],
    fontsize="x-small", loc="lower center", ncols=2,
)
ax_pss.set_xlim(0, 100)
ax_pss.set_ylim(0, 1)
ax_pss.set_xlabel(r"Contrails classed as long-lived / \%")
ax_pss.set_ylabel(r"Peirce skill (hit rate -- false alarm rate)")
ax_pss.set_title("(c)", loc="left", fontsize="small")
fig.savefig("paper/output/fig07_tsubl.pdf")

# %%
