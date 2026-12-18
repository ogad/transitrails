# %%
from transitrails.paths import OUTPUT_DIR, TABLES_DIR
from transitrails.record import Tee
from matplotlib import scale
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import datetime as dt

from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from transitrails.camera.load_detection_data import read_monthly_data
from transitrails.camera.load_image_data import get_number_of_images
from transitrails.camera.daylight import ANALYSIS_WINDOW, MIN_SUN_ELEVATION_DEG, in_analysis, analysis_images
from transitrails.day_bootstrap import DayBootstrap

from transitrails.sac import t_crit_sac


# %%
def load_data():
    # Number of detection attempts (images), in daylight only: see
    # transitrails.camera.daylight for why low-sun images are excluded.
    n_images_sirta = get_number_of_images("srf02-01", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)
    n_images_cobalt = get_number_of_images("COBALT", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW)

    outdir = OUTPUT_DIR

    df_sirta = pd.read_parquet(
        OUTPUT_DIR
        / "measured_detections_sirta_xarray.pq"
    )
    dfs_cobalt = []
    for cam in ["3-7", "5-1", "5-3", "5-4"]:
        df_cobalt = pd.read_parquet(
            OUTPUT_DIR
            / f"measured_detections_cobalt_{cam}_xarray.pq"
        )
        df_cobalt['camera'] = cam

        df_met_cobalt = pd.read_parquet(
            OUTPUT_DIR
            / f"detection_meteorology_cobalt_{cam}_xarray.pq"
        )
        df_cobalt = df_cobalt.merge(
            df_met_cobalt, on=["icao", "time"], how="left", suffixes=("", "_met")
        )

        df_cobalt["p_wv"] = (
            df_cobalt.pressure * df_cobalt.q / (0.622 + (1 - 0.622) * df_cobalt.q) * 100
        )
        df_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_cobalt.t)
        df_cobalt["rhi"] = df_cobalt.p_wv / df_cobalt.p_i_sat

        dfs_cobalt.append(df_cobalt)

    df_cobalt = pd.concat(dfs_cobalt, ignore_index=True)

    df_met_sirta = pd.read_parquet(
        OUTPUT_DIR
        / "detection_meteorology_sirta_xarray.pq"
    )
    df_sirta = df_sirta.merge(
        df_met_sirta, on=["icao", "time"], how="left", suffixes=("", "_met")
    )
    df_sirta["p_wv"] = (
        df_sirta.pressure * df_sirta.q / (0.622 + (1 - 0.622) * df_sirta.q) * 100
    )
    df_sirta["p_i_sat"] = p_i_0_murphy_koop(df_sirta.t)
    df_sirta["rhi"] = df_sirta.p_wv / df_sirta.p_i_sat

    df_counter_sirta = pd.read_parquet(outdir / "counterfactual_meteorology_sirta.pq")
    df_counter_sirta["p_wv"] = (
        df_counter_sirta.pressure
        * df_counter_sirta.q
        / (0.622 + (1 - 0.622) * df_counter_sirta.q)
        * 100
    )
    df_counter_sirta["p_i_sat"] = p_i_0_murphy_koop(df_counter_sirta.t)
    df_counter_sirta["rhi"] = df_counter_sirta.p_wv / df_counter_sirta.p_i_sat
    df_counter_cobalt = pd.read_parquet(outdir / "counterfactual_meteorology_cobalt.pq")

    df_counter_cobalt["p_wv"] = (
        df_counter_cobalt.pressure
        * df_counter_cobalt.q
        / (0.622 + (1 - 0.622) * df_counter_cobalt.q)
        * 100
    )
    df_counter_cobalt["p_i_sat"] = p_i_0_murphy_koop(df_counter_cobalt.t)
    df_counter_cobalt["rhi"] = df_counter_cobalt.p_wv / df_counter_cobalt.p_i_sat

    # Daylight only, matching the image counts above
    df_sirta = df_sirta[in_analysis(df_sirta.time, "srf02-01")].copy()
    df_cobalt = df_cobalt[in_analysis(df_cobalt.time, df_cobalt.camera)].copy()
    df_counter_sirta = df_counter_sirta[  # SIRTA counterfactual time column is "date"
        in_analysis(df_counter_sirta.date, df_counter_sirta.camera)
    ].copy()
    df_counter_cobalt = df_counter_cobalt[
        in_analysis(df_counter_cobalt.time, df_counter_cobalt.camera)
    ].copy()

    # SAC threshold (transitrails.sac: RHi converted to liquid RH), for the
    # central engine efficiency and the 0.2-0.4 sensitivity range
    for d in (df_sirta, df_cobalt, df_counter_sirta, df_counter_cobalt):
        for col, eta in (("t_crit_central", 0.3), ("t_crit_low", 0.4), ("t_crit_high", 0.2)):
            d[col] = t_crit_sac(d.t, d.rhi, d.pressure * 100, eta=eta)
        d["delta_t_sac"] = d.t - d.t_crit_central

    scale_factor_sirta = n_images_sirta / len(df_counter_sirta)
    scale_factor_cobalt = n_images_cobalt / len(df_counter_cobalt)

    return (
        (df_sirta, df_cobalt),
        (df_counter_sirta, df_counter_cobalt),
        (scale_factor_sirta, scale_factor_cobalt),
    )


# Day-block bootstrap (transitrails.day_bootstrap). Each site's detections and
# counterfactual are registered by DataFrame index, so plot_row's column
# arguments (e.g. df_sirta.t, df_sirta.q * 1000) can be traced back to their
# times and site. Indexes are compared by value: pandas 3 gives each column its
# own Index object.
_SITES = []  # (detection index, counterfactual index, site)


def register_site(df_det, det_times, df_cf, cf_times, image_times):
    site = dict(
        bs=DayBootstrap(image_times, det_times, cf_times),
        det_t=np.asarray(det_times), cf_t=np.asarray(cf_times),
    )
    site["n_img"] = site["bs"].total(image_times)
    site["n_cf"] = site["bs"].total(site["cf_t"])
    if any(df_det.index.equals(d) for d, _, _ in _SITES):
        raise ValueError("two sites have the same detection index")
    _SITES.append((df_det.index, df_cf.index, site))


def calculate_bootstrap_stats(det_arr, counter_arr, bins, scale_factor=None):
    """Binned detection rate with a day-block 95% CI.

    Returns {"det", "counter", "ratio"}: each (point estimate, low, high) per
    bin. The point estimate is the full-data value; the bounds are the 2.5 and
    97.5 percentiles over replicates that resample days. `scale_factor` is not
    needed (it is implied by the image and counterfactual counts) and kept for
    the call signature.
    """
    match = [(c, s) for d, c, s in _SITES if det_arr.index.equals(d)]
    if len(match) != 1:
        raise KeyError("detections not from a registered site")
    cf_index, site = match[0]
    if not counter_arr.index.equals(cf_index):
        raise ValueError("detections and counterfactual are from different sites")
    bs, n_bins = site["bs"], len(bins) - 1
    det_bin = np.digitize(det_arr.values, bins) - 1   # out-of-range -> dropped
    cf_bin = np.digitize(counter_arr.values, bins) - 1
    det = bs.total(site["det_t"], bins=det_bin, n_bins=n_bins)       # (B+1, n_bins)
    cf = bs.total(site["cf_t"], bins=cf_bin, n_bins=n_bins)
    flights = cf / site["n_cf"][:, None] * site["n_img"][:, None]     # scaled to all flights
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = 100 * det / flights

    def summ(r):
        pt, (lo, hi) = bs.ci(r)
        return pt, lo, hi

    return {"det": summ(det), "counter": summ(flights), "ratio": summ(ratio)}


def plot_row(
    ax_right,
    det_series,
    counter_series,
    bins,
    xlabel,
    scale_factor,
    log_x=False,
    color="C0",
    **kwargs,
):
    stats = calculate_bootstrap_stats(det_series, counter_series, bins, scale_factor)

    bin_widths = np.diff(bins)
    if log_x:
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

    def get_yerr(stat_key):
        mean, low, high = stats[stat_key]
        return np.array([mean - low, high - mean])

    # # --- Left Axis: Counts ---
    # # 1. Background: All Aircraft (Scaled)
    # ax_left.bar(
    #     bin_centers,
    #     stats["counter"][0],
    #     width=bin_widths,
    #     yerr=get_yerr("counter"),
    #     color="C0",
    #     alpha=0.3,
    #     label="All aircraft",
    #     capsize=1.,
    #     error_kw=dict(ecolor="gray", elinewidth=0.5, capthick=0.5),
    # )

    # # 2. Foreground: Detections
    # ax_left.bar(
    #     bin_centers,
    #     stats["det"][0],
    #     width=bin_widths,
    #     yerr=get_yerr("det"),
    #     color="C0",
    #     capsize=1.,
    #     error_kw=dict(elinewidth=0.5, capthick=0.5),
    #     label="Detections",
    # )

    # if log_x:
    #     ax_left.set_xscale("log")
    # ax_left.set_xlabel(xlabel)
    # ax_left.set_ylabel("Number of flights")
    # ax_left.legend(loc="upper right", fontsize="small")

    # --- Right Axis: Fraction ---
    ax_right.step(
        bin_centers,
        stats["ratio"][0],
        where="mid",
        color=color,
        linewidth=1,
        **kwargs,
    )
    ax_right.errorbar(
        bin_centers,
        stats["ratio"][0],
        yerr=get_yerr("ratio"),
        fmt="none",
        ecolor=color,
        elinewidth=0.5,
        capsize=1.0,
        capthick=0.5,
        label=r"90\% CI",
        **kwargs,
    )

    if log_x:
        ax_right.set_xscale("log")
    ax_right.set_xlabel(xlabel)
    ax_right.set_ylabel(r"Detection rate (\%)")
    # ax_right.legend(loc="upper right", fontsize="small")


if __name__ == "__main__":

    (
        (df_sirta, df_cobalt),
        (df_counter_sirta, df_counter_cobalt),
        (scale_factor_sirta, scale_factor_cobalt),
    ) = load_data()

    # Day-block bootstrap sets, one per site (SIRTA counterfactual time is "date")
    register_site(df_sirta, df_sirta.time, df_counter_sirta, df_counter_sirta.date,
                  analysis_images(["srf02-01"]).time)
    register_site(df_cobalt, df_cobalt.time, df_counter_cobalt, df_counter_cobalt.time,
                  analysis_images(["3-7", "5-1", "5-3", "5-4"]).time)

    # Setup figure: 5 rows, 2 columns
    fig, axes = plt.subplots(
        3, 2, figsize=(12.5 / 2.54, 12.5 / 2.54), constrained_layout=True
    )

    iter_axs = iter(axes.flatten())

    # 1. Temperature
    bins_t = np.linspace(195, 260, 62)
    ax = next(iter_axs)
    plot_row(
        ax,
        df_sirta.t,
        df_counter_sirta.t,
        bins_t,
        "Temperature (K)",
        scale_factor_sirta,
        color="C1",
    )
    plot_row(
        ax,
        df_cobalt.t,
        df_counter_cobalt.t,
        bins_t,
        "Temperature (K)",
        scale_factor_cobalt,
        color="C0",
    )

    # 1. Temperature below sac.
    bins_dt = np.linspace(-32, 17, 50)
    ax = next(iter_axs)
    plot_row(
        ax,
        df_sirta.delta_t_sac,
        df_counter_sirta.delta_t_sac,
        bins_dt,
        "Temperature difference to SAC critical temperature (K)",
        scale_factor_sirta,
        color="C1",
        # alpha=0.2,
    )
    plot_row(
        ax,
        df_cobalt.delta_t_sac,
        df_counter_cobalt.delta_t_sac,
        bins_dt,
        "Temperature difference to SAC critical temperature (K)",
        scale_factor_cobalt,
        color="C0",
        # alpha=0.2,
    )
    # plot_row(
    #     ax,
    #     df_sirta.delta_t_sac[df_sirta.visible_range.isnull()],
    #     df_counter_sirta.delta_t_sac[df_counter_sirta.visible_range.isnull()],
    #     bins_dt,
    #     "Temperature difference to SAC critical temperature (K)",
    #     scale_factor_sirta,
    #     color="C1",
    # )
    # plot_row(
    #     ax,
    #     df_cobalt.delta_t_sac[df_cobalt.visible_range.isnull()],
    #     df_counter_cobalt.delta_t_sac[df_counter_cobalt.visible_range.isnull()],
    #     bins_dt,
    #     "Temperature difference to SAC critical temperature (K)",
    #     scale_factor_cobalt,
    #     color="C0",
    # )
    # ax.set_ylim(-0.5, 63)

    # 3. Specific Humidity
    bins_q = np.logspace(-3.2, 0.2, 61)
    ax = next(iter_axs)
    plot_row(
        ax,
        df_sirta.q * 1000,
        df_counter_sirta.q * 1000,
        bins_q,
        "Specific humidity (g/kg)",
        scale_factor_sirta,
        log_x=True,
        color="C1",
    )
    plot_row(
        ax,
        df_cobalt.q * 1000,
        df_counter_cobalt.q * 1000,
        bins_q,
        "Specific humidity (g/kg)",
        scale_factor_cobalt,
        color="C0",
        log_x=True,
    )

    # 4. RHi
    bins_rhi = np.linspace(0, 1.4, 36)
    ax = next(iter_axs)
    plot_row(
        ax,
        df_sirta.rhi,
        df_counter_sirta.rhi,
        bins_rhi,
        "Relative humidity wrt. ice",
        scale_factor_sirta,
        color="C1",
    )
    plot_row(
        ax,
        df_cobalt.rhi,
        df_counter_cobalt.rhi,
        bins_rhi,
        "Relative humidity wrt. ice",
        scale_factor_cobalt,
        color="C0",
    )

    # for ax in axes[:,0]:
    # 2. Pressure
    bins_p = np.linspace(110, 550, 23)
    ax = next(iter_axs)
    plot_row(
        ax,
        df_sirta.pressure,
        df_counter_sirta.pressure,
        bins_p,
        "Pressure (hPa)",
        scale_factor_sirta,
        color="C1",
    )
    plot_row(
        ax,
        df_cobalt.pressure,
        df_counter_cobalt.pressure,
        bins_p,
        "Pressure (hPa)",
        scale_factor_cobalt,
        color="C0",
    )

    # ax.set_yscale("log")
    # for ax in axes[1:,0]:
    # ax.get_legend().remove()

    char = iter("abcdefghijklmnopqrstuvwxyz")
    for ax in axes.flatten():
        ax.set_title(f"({next(char)})", loc="left", fontsize="small")

    axes[2, 1].remove()  # Remove the empty subplot
    axes[0, 0].legend(
        handles=[
            plt.Line2D([0], [0], color="C1", label="SIRTA"),
            plt.Line2D([0], [0], color="C0", label="COBALT"),
        ],
        loc="upper right",
        fontsize="small",
    )

    fig.savefig("paper/output/fig06.pdf")

    total_detections = len(df_sirta) + len(df_cobalt)
    total_flights = (len(df_counter_sirta) * scale_factor_sirta) + (
        len(df_counter_cobalt) * scale_factor_cobalt
    )
    scale_factor = total_flights / (len(df_counter_sirta) + len(df_counter_cobalt))
    df = pd.concat([df_sirta, df_cobalt], ignore_index=True)
    df_counter = pd.concat([df_counter_sirta, df_counter_cobalt], ignore_index=True)

    def print_stats(df, df_counter, scale_factor):
        print(
            f"Contrails are detected in {len(df)} out of {len(df_counter) * scale_factor} total flights ({len(df) / (len(df_counter)*scale_factor)*100:.2f}%)."
        )
        print(
            f"SAC is satisfied in {(df.t<df.t_crit_central).mean()*100:.2f}% of detections. (Range based on G: {((df.t<df.t_crit_low).mean()*100):.2f}% - {((df.t<df.t_crit_high).mean()*100):.2f}%)."
        )
        print(
            f"SAC is satisfied in {(df_counter.t<df_counter.t_crit_central).mean()*100:.2f}% of all flights. (Range based on G: {((df_counter.t<df_counter.t_crit_low).mean()*100):.2f}% - {((df_counter.t<df_counter.t_crit_high).mean()*100):.2f}%)."
        )
        print(
            f"{len(df) / (len(df_counter)*scale_factor)*100:.2f}% of all flights are detected."
        )

        print(f"ISSR found in {((df_counter.rhi>1.0).mean()*100):.2f}% of flights.")
        print(
            f"Joint SAC+ISSR found in {(((df_counter.rhi>1.0) & (df_counter.t<df_counter.t_crit_central)).mean()*100):.2f}% of flights."
        )

        n_sac = (
            (df_counter.t < df_counter.t_crit_central).mean()
            * len(df_counter)
            * scale_factor
        )
        n_det_sac = (df.t < df.t_crit_central).mean() * len(df)
        print(f"Of flights satisfying SAC, {n_det_sac / n_sac *100:.2f}% are detected.")

        n_well_below_sac = (
            (df_counter.t < (df_counter.t_crit_central - 10)).mean()
            * len(df_counter)
            * scale_factor
        )
        n_det_well_below_sac = (df.t < (df.t_crit_central - 10)).mean() * len(df)
        print(
            f"Of flights well below SAC (-10K), {n_det_well_below_sac / n_well_below_sac *100:.2f}% are detected."
        )

    tee = Tee(TABLES_DIR / "fig06_stats.txt")
    print("SIRTA:")
    print_stats(df_sirta, df_counter_sirta, scale_factor_sirta)
    print("\nCOBALT:")
    print_stats(df_cobalt, df_counter_cobalt, scale_factor_cobalt)
    print("\nCombined:")
    print_stats(df, df_counter, scale_factor)
    tee.close()


# %%
fig, ax = plt.subplots(figsize=(3, 2))

# 1. Temperature below sac.
bins_dt = np.linspace(-32, 16, 25)
plot_row(
    ax,
    df_sirta.delta_t_sac,
    df_counter_sirta.delta_t_sac,
    bins_dt,
    "Temperature difference to SAC critical temperature (K)",
    scale_factor_sirta,
    color="C1",
    # alpha=0.2,
)
plot_row(
    ax,
    df_cobalt.delta_t_sac,
    df_counter_cobalt.delta_t_sac,
    bins_dt,
    "Temperature difference to SAC critical temperature (K)",
    scale_factor_cobalt,
    color="C0",
    # alpha=0.2,
)
# plot_row(
#     ax,
#     df_sirta.delta_t_sac[df_sirta.visible_range.isnull()],
#     df_counter_sirta.delta_t_sac[df_counter_sirta.visible_range.isnull()],
#     bins_dt,
#     "Temperature difference to SAC critical temperature (K)",
#     scale_factor_sirta,
#     color="C1",
# )
# plot_row(
#     ax,
#     df_cobalt.delta_t_sac[df_cobalt.visible_range.isnull()],
#     df_counter_cobalt.delta_t_sac[df_counter_cobalt.visible_range.isnull()],
#     bins_dt,
#     "Temperature difference to SAC critical temperature (K)",
#     scale_factor_cobalt,
#     color="C0",
# )
ax.set_ylim(-0.5, 60)


# %%
