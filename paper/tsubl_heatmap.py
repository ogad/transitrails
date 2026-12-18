# %%
"""
Heat map of the analytical time to complete sublimation, t_subl, for transient
contrails as a function of ambient temperature and RHi, with lifetime contours
overlaid for several pressures.

t_subl follows from the Schumann et al. (1998) dilution profile:
    t_subl / 1 s = (EI_H2O / (7000 eps) * p / Delta_e_subl) ** (1 / 0.8)
where Delta_e_subl = G * Delta_T_subl is the total-water excess at the point
where the mixing line rejoins ice saturation.
"""

from transitrails.paths import OUTPUT_DIR
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --- Constants (Jet A-1) ------------------------------------------------------
EI_H2O = 1.23  # kg water per kg fuel
Q_FUEL = 43.2e6  # J per kg fuel
CP_AIR = 1004.0  # J kg-1 K-1
EPS = 0.622  # M_w / M_air
ETA = 0.3  # overall propulsion efficiency
BETA_S98 = 0.8  # Schumann et al. (1998) dilution exponent
N_S98 = 7000.0  # Schumann et al. (1998) dilution ratio at t = 1 s


# --- Thermodynamics (Murphy and Koop, 2005) ----------------------------------
def e_ice(T):
    """Saturation vapour pressure over ice (Pa)."""
    return np.exp(9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T)


def e_liq(T):
    """Saturation vapour pressure over supercooled liquid water (Pa)."""
    return np.exp(
        54.842763
        - 6763.22 / T
        - 4.210 * np.log(T)
        + 0.000367 * T
        + np.tanh(0.0415 * (T - 218.8))
        * (53.878 - 1331.22 / T - 9.44523 * np.log(T) + 0.014025 * T)
    )


def d_dT(func, T, h=1e-3):
    """Centred finite-difference derivative of a saturation curve."""
    return (func(T + h) - func(T - h)) / (2 * h)


def mixing_gradient(p, eta=ETA):
    """Schmidt-Appleman mixing line gradient G (Pa K-1), Schumann (1996)."""
    return EI_H2O * CP_AIR * p / (EPS * Q_FUEL * (1 - eta))


# --- Vectorised root finding --------------------------------------------------
def bisect(f, lo, hi, n_iter=60):
    """Elementwise bisection; assumes f(lo) and f(hi) differ in sign."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    f_lo = f(lo)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        same = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(same, mid, lo)
        f_lo = np.where(same, f_mid, f_lo)
        hi = np.where(same, hi, mid)
    return 0.5 * (lo + hi)


def tangent_offset(e_sat, T_a, G, dT_max=150.0):
    """Temperature excess at which the saturation curve's slope equals G.

    This is where (mixing line - saturation curve) is maximised.
    Returns 0 where the curve is already steeper than G at ambient.
    """
    g = lambda dT: d_dT(e_sat, T_a + dT) - G
    zeros = np.zeros_like(T_a)
    dT_star = bisect(g, zeros, np.full_like(T_a, dT_max))
    return np.where(g(zeros) >= 0, 0.0, dT_star)


# --- Contrail diagnostics -----------------------------------------------------
def contrail_forms(T_a, RHi, p, eta=ETA):
    """Schmidt-Appleman criterion: does the mixing line reach liquid saturation?"""
    G = mixing_gradient(p, eta)
    e_amb = RHi * e_ice(T_a)
    dT_star = tangent_offset(e_liq, T_a, G)
    return e_amb + G * dT_star - e_liq(T_a + dT_star) > 0


def sublimation_time(T_a, RHi, p, eta=ETA):
    """Analytical time to complete sublimation, t_subl (s).

    NaN where no contrail forms (SAC not met) or no ice supersaturation occurs.
    """
    G = mixing_gradient(p, eta)
    e_amb = RHi * e_ice(T_a)
    f = lambda dT: e_amb + G * dT - e_ice(T_a + dT)

    # The mixing line exceeds ice saturation between two roots of f; complete
    # sublimation is the root nearer ambient, bracketed by [0, tangent point].
    dT_star = tangent_offset(e_ice, T_a, G)
    ice_supersat = f(dT_star) > 0
    dT_subl = bisect(f, np.zeros_like(T_a), dT_star)

    delta_e_subl = G * dT_subl
    with np.errstate(divide="ignore", invalid="ignore"):
        t_subl = (EI_H2O / (N_S98 * EPS) * p / delta_e_subl) ** (1 / BETA_S98)

    valid = ice_supersat & contrail_forms(T_a, RHi, p, eta) & (RHi < 1)
    return np.where(valid, t_subl, np.nan)


# --- Figure -------------------------------------------------------------------
def plot_lifetime_heatmap(
    T_range=(200.0, 230.0),
    RHi_range=(0.0, 1.0),
    pressures_hPa=(200, 250, 300),
    p_ref_hPa=250,
    levels=(3, 10, 30),
    t_lims=(1.0, 100.0),
    hatch_beyond_s=30.0,
    eta=ETA,
    fname="paper/output/fig_tsubl_heatmap.pdf",
):
    T = np.linspace(*T_range, 351)
    RHi = np.linspace(*RHi_range, 250)
    TT, RR = np.meshgrid(T, RHi)
    linestyles = ["--", "-", ":", "-."]

    fig, ax = plt.subplots(figsize=(8/2.54, 6/2.54), constrained_layout=True)
    ax.invert_yaxis()

    # Background: t_subl at the reference pressure
    p_ref = p_ref_hPa * 100.0
    t_ref = np.ma.masked_invalid(sublimation_time(TT, RR, p_ref, eta))
    pcm = ax.pcolormesh(
        RHi * 100, T, t_ref.T, norm=LogNorm(*t_lims), cmap="viridis", shading="auto", edgecolors='face'
    )

    # No contrail formation at the reference pressure
    no_form = (~contrail_forms(TT, RR, p_ref, eta)).astype(float)
    ax.contourf(RHi * 100, T, no_form.T, levels=[0.5, 1.5], colors="0.88")

    # Optional: lifetimes beyond the jet-phase validity limit
    if hatch_beyond_s is not None:
        ax.contourf(
            RHi * 100, T, t_ref.filled(np.nan).T,
            levels=[hatch_beyond_s, np.inf], colors="none", hatches=["///"], 
        )

    # Lifetime contours and SAC boundaries for each pressure
    handles = []
    for p_hPa, ls in zip(pressures_hPa, linestyles):
        p = p_hPa * 100.0
        t = np.ma.masked_invalid(sublimation_time(TT, RR, p, eta))
        cs = ax.contour(
            RHi * 100, T, t.T, levels=levels, colors="k", linestyles=ls, linewidths=1.2
        )
        if p_hPa == p_ref_hPa:
            ax.clabel(cs, fmt=lambda v: f"{v:g} s", fontsize=8)
        ax.contour(
            RHi * 100, T, contrail_forms(TT, RR, p, eta).T.astype(float),
            levels=[0.5], colors="0.45", linestyles=ls, linewidths=0.9,
        )
        handles.append(Line2D([], [], color="k", ls=ls, label=f"{p_hPa} hPa"))

    handles.append(Patch(facecolor="0.88", label=f"No contrail ({p_ref_hPa} hPa)"))
    if hatch_beyond_s is not None:
        handles.append(
            Patch(facecolor="none", hatch="//////", edgecolor="k",
                  label=f"$>$ {hatch_beyond_s:g} s ({p_ref_hPa} hPa)")
        )

    ax.set_ylabel(r"Ambient temperature, $T_\mathrm{amb}$ (K)")
    ax.set_xlabel(r"Ambient RHi, $\mathrm{RHi}_\mathrm{amb}$ (\%)")
    ax.legend(handles=handles, loc="upper right", fontsize='x-small', framealpha=0.9)
    cb = fig.colorbar(pcm, ax=ax, extend="max")
    cb.set_label(
        rf"Time to complete sublimation, $t_\mathrm{{subl}}$ (s) at {p_ref_hPa} hPa"
    )

    fig.savefig(fname, bbox_inches="tight")
    return fig, ax


def load_counterfactual(source="cobalt"):
    """Counterfactual (all-traffic) meteorology with RHi and per-flight t_subl."""
    import pandas as pd
    from pathlib import Path

    path = (OUTPUT_DIR
            / f"counterfactual_meteorology_{source}.pq")
    df = pd.read_parquet(path)
    p_wv = df.pressure * df.q / (EPS + (1 - EPS) * df.q) * 100
    df["rhi"] = p_wv / e_ice(df.t)
    df["tsubl"] = sublimation_time(
        df.t.values, df.rhi.values, df.pressure.values * 100
    )
    return df


def plot_traffic_meteorology(
    source="cobalt",
    T_range=(200.0, 245.0),
    RHi_range=(0.0, 1.4),
    pressures_hPa=(200, 250, 300),
    t_contour=30.0,
    eta=ETA,
    fname="paper/output/fig_tsubl_traffic_cobalt.pdf",
):
    """Distribution of ambient (T, RHi) at the location of air traffic, with
    the t_subl = t_contour isoline and SAC boundary for several pressures."""
    df = load_counterfactual(source)
    n = len(df)

    # Per-flight classification, each flight at its own pressure
    persist = df.rhi >= 1.0
    no_sac = df.tsubl.isna() & ~persist
    short = df.tsubl < t_contour
    long = df.tsubl >= t_contour
    print(f"{source}: N = {n}, p = {df.pressure.median():.0f} hPa (median)")
    for lab, m in [("t_subl < 30 s", short), ("t_subl >= 30 s", long),
                   ("RHi >= 100%", persist), ("no SAC", no_sac)]:
        print(f"  {lab:>15s}: {100 * m.mean():5.1f}%")

    fig, ax = plt.subplots(figsize=(8/2.54, 6/2.54), constrained_layout=True)
    ax.invert_yaxis()

    # Traffic density (percentage of flights per bin)
    x_edges = np.linspace(RHi_range[0] * 100, RHi_range[1] * 100, 36)
    y_edges = np.linspace(*T_range, 31)
    H, _, _ = np.histogram2d(df.rhi * 100, df.t, bins=[x_edges, y_edges])
    H = np.ma.masked_equal(100 * H / n, 0)
    pcm = ax.pcolormesh(x_edges, y_edges, H.T, cmap="Blues", shading="flat",
                        edgecolors="face", vmin=0, vmax=0.5)

    # Isolines and SAC boundaries on a fine grid
    T = np.linspace(*T_range, 351)
    RHi = np.linspace(*RHi_range, 281)
    TT, RR = np.meshgrid(T, RHi)
    linestyles = ["--", "-", ":", "-."]
    handles = []
    for p_hPa, ls in zip(pressures_hPa, linestyles):
        p = p_hPa * 100.0
        t = np.ma.masked_invalid(sublimation_time(TT, RR, p, eta))
        ax.contour(RHi * 100, T, t.T, levels=[t_contour], colors="k",
                   linestyles=ls, linewidths=1.2)
        ax.contour(RHi * 100, T, contrail_forms(TT, RR, p, eta).T.astype(float),
                   levels=[0.5], colors="0.45", linestyles=ls, linewidths=0.9)
        handles.append(Line2D([], [], color="k", ls=ls, label=f"{p_hPa} hPa"))
    ax.axvline(100, color="C3", lw=0.9)

    handles += [
        Line2D([], [], color="k", lw=1.2,
               label=rf"$t_\mathrm{{subl}} = {t_contour:g}$ s"),
        Line2D([], [], color="0.45", lw=0.9, label="SAC"),
        Line2D([], [], color="C3", lw=0.9, label=r"RHi = 100\%"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize="x-small",
              framealpha=0.9)

    ax.text(
        0.98, 0.02,
        rf"$t_\mathrm{{subl}} < {t_contour:g}$ s: {100 * short.mean():.0f}\%"
        "\n"
        rf"$t_\mathrm{{subl}} \geq {t_contour:g}$ s: {100 * long.mean():.0f}\%"
        "\n"
        rf"RHi $\geq$ 100\%: {100 * persist.mean():.0f}\%"
        "\n"
        rf"No SAC: {100 * no_sac.mean():.0f}\%",
        transform=ax.transAxes, ha="right", va="bottom", fontsize="x-small",
        bbox=dict(facecolor="w", edgecolor="0.8", alpha=0.9),
    )

    ax.grid(False)
    ax.set_xlim(RHi_range[0] * 100, RHi_range[1] * 100)
    ax.set_ylim(T_range[1], T_range[0])
    ax.set_ylabel(r"Ambient temperature, $T_\mathrm{amb}$ (K)")
    ax.set_xlabel(r"Ambient RHi, $\mathrm{RHi}_\mathrm{amb}$ (\%)")
    cb = fig.colorbar(pcm, ax=ax, extend="max")
    cb.set_label(f"Flights per bin (\\%), {source.upper()} (N = {n})")

    fig.savefig(fname, bbox_inches="tight")
    return fig, ax


if __name__ == "__main__":
    # Sanity check against the numerical example (expect ~15.6 s)
    print(sublimation_time(np.array(218.0), np.array(0.6), 300e2))
    plot_lifetime_heatmap()
    plot_traffic_meteorology("cobalt")
    plt.show()
# %%
    import pandas as pd
    from pathlib import Path
    from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

    outdir = OUTPUT_DIR


    df = pd.read_parquet(outdir/"measured_detections_sirta_xarray.pq"
    )
    df_met = pd.read_parquet(
        outdir
        / "detection_meteorology_sirta_xarray.pq"
    )
    df = df.merge(df_met, on=["icao", "time"], how="left", suffixes=("", "_met"))

    df["p_wv"] = df.pressure * df.q / (0.622 + (1 - 0.622) * df.q) * 100
    df["p_i_sat"] = p_i_0_murphy_koop(df.t)
    df["rhi"] = df.p_wv / df.p_i_sat
    df['tsubl'] = sublimation_time(df.t, df.rhi, df.pressure*100)


    df_counter = pd.read_parquet(outdir / "counterfactual_meteorology_sirta.pq")

    df_counter["p_wv"] = (
        df_counter.pressure * df_counter.q / (0.622 + (1 - 0.622) * df_counter.q) * 100
    )
    df_counter["p_i_sat"] = p_i_0_murphy_koop(df_counter.t)
    df_counter["rhi"] = df_counter.p_wv / df_counter.p_i_sat

    # using df_counter.t, df_counter.rhi, and df_counter.pressure, predict a lifetime.
    df_counter['tsubl'] = sublimation_time(df_counter.t, df_counter.rhi, df_counter.pressure*100)


    # %%

    # %%
