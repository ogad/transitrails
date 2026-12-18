# %%

from matplotlib.lines import Line2D
from transitrails.model import ContrailSimulation
from paper.baseline import BASELINE
from transitrails.misc import psat_ice, psat_liq
from transitrails.model.plotting import (
    plot_growth_sources_sinks,
    plot_thermodynamics,
    plot_optical_depth,
    plot_growth_evolution,
)
from matplotlib import pyplot as plt
import numpy as np

from scipy.interpolate import interp1d
from transitrails.model.core import thermodynamics as therm
from transitrails.model.results import observable_lifetime  # adjust path if needed

# ---------------------------------------------------------------- visual language
LW_STATE, LW_REF, LW_ANNO = 1.4, 0.9, 0.6

STATE = dict(color="k", lw=LW_STATE, ls="-")  # what the plume does
MIXING = dict(color="#c0392b", lw=LW_REF, ls="-")  # counterfactual mixing line
SAT_I = dict(color="0.45", lw=LW_REF, ls="--")  # ice saturation
SAT_L = dict(color="0.45", lw=LW_REF, ls=":")  # liquid saturation
AMB = dict(color="0.45", lw=LW_REF, ls="-.")  # ambient value
ANNO = dict(color="#9ecae1", lw=LW_ANNO, ls="-")  # events
THRESH = dict(color="#2171b5", lw=LW_ANNO, ls="--")  # detection threshold

FORCE_1 = dict(color="#762a83", lw=LW_REF, ls="-")  # cooling  — dilution-driven
FORCE_2 = dict(color="#af8dc3", lw=LW_REF, ls="-")  # mixing   — dilution-driven
RESPOND = dict(color="#1b7837", lw=LW_REF, ls="-")  # microphysics response
NET = dict(color="k", lw=LW_STATE, ls="-")  # what the plume actually does

TAU_THRESH = 0.5

plt.rcParams.update(
    {
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
)


def timescale_ratio(sim, res):
    """Ratio of the vapour relaxation timescale to the dilution forcing timescale.
    eps << 1 => plume pinned at ice saturation, lifetime is thermodynamic."""
    R_GAS, M_W = 8.314, 18.015e-3
    g = sim.ice_growth_results
    t, r = g["time"], np.maximum(g["radius"], 1e-12)

    ut, ui = np.unique(sim.mixing.t(), return_index=True)
    T = interp1d(ut, sim.T[ui], fill_value="extrapolate")(t)
    omega = interp1d(ut, sim.mixing.omega[ui], fill_value="extrapolate")(t)
    D_dil = interp1d(ut, sim.mixing.D[ui], fill_value="extrapolate")(t)

    n_i = sim.total_activated[sim.n_0_index] * (D_dil / sim.mixing.D[sim.n_0_index])

    P = sim.mixing.pressure
    D_w = 0.211 * (T / 273.15) ** 1.94 * (101325 / P) * 1e-4
    v_th = np.sqrt(8 * R_GAS * T / (np.pi * M_W))

    kn_corr = 1 + r * v_th / (4 * D_w)  # 1 => kinetic, >>1 => diffusive
    tau_relax = kn_corr / (np.pi * r**2 * n_i * v_th)
    return t, tau_relax, 1 / omega, omega * tau_relax, kn_corr


sim = ContrailSimulation(
    # mixing_model="hybrid",
    # beta=1.1,
    mixing_model="single_stage",
    beta=0.8,
    tau_m=(60 / 7000) ** (1 / 0.8),
    **BASELINE,  # traffic-median ambient state, see paper/baseline.py
    nvPM_EI=1e16,
)
res = sim.run()
plot_thermodynamics(res)

fig, axs = plt.subplots(
    3, 2, figsize=(14 / 2.54, 14 / 2.54), sharex=True, layout="compressed"
)
(ax_temp, ax_rh), (ax_forcing, ax_timescales), (ax_radius, ax_tau) = axs


pw_amb = psat_ice(sim.mixing.T_a) * sim.mixing.RHi_a

ax_rh.axhline(1, label="Ice saturation", **SAT_I)
ax_rh.plot(
    res.time, psat_liq(res.T) / psat_ice(res.T), label="Liquid saturation", **SAT_L
)
ax_rh.plot(
    res.time, res.mixing._p_mw_vals / psat_ice(res.T), label="Mixing line", **MIXING
)
ax_rh.plot(
    res.time,
    res.true_pw_evolution / psat_ice(res.T),
    label="Modelled properties",
    **STATE,
)
ax_rh.set_ylabel("Relative humidity over ice")

plot_growth_sources_sinks(
    res,
    ax=ax_forcing,
    x="time",
    per_log_t=True,
    log_s=True,
    stys=[FORCE_1, FORCE_2, RESPOND, NET],
)

ax_temp.plot(res.time, res.T - sim.mixing.T_a, label="Plume", **STATE)
ax_temp.set(
    yscale="log",
    ylabel=r"Plume temperature excess, $\Delta T$ (K)",
    ylim=(0.1, 100),
)

secax = ax_temp.secondary_yaxis(
    "right", functions=(lambda dT: dT, lambda T: T), label="Plume temperature (K)"
)
secax.set_yticks(
    [0.1, 1, 10, 300 - sim.mixing.T_a],
    [sim.mixing.T_a + 0.1, int(sim.mixing.T_a + 1), int(sim.mixing.T_a + 10), 300],
)
secax.set_ylabel("Plume temperature (K)")

od = res.optical_depth_results
ax_tau.plot(od["time"], od["optical_depth"], **STATE)
ax_tau.axhline(0.0, **THRESH)
vis = od["optical_depth"] > TAU_THRESH
if vis.any():
    ax_tau.axvspan(
        od["time"][vis][0], od["time"][vis][-1], color="#9ecae1", alpha=0.3, lw=0
    )
ax_tau.set(ylim=(0, None), ylabel="Optical thickness")

# One line through liquid then ice, so the mass-conserving radius step at
# freezing (ice is less dense than water) shows as a vertical segment.
phases = [r for r in (res.liquid_growth_results, res.ice_growth_results) if r]
ax_radius.plot(
    np.concatenate([r["time"] for r in phases]),
    np.concatenate([r["radius"] for r in phases]) * 1e6,
    **STATE,
)
ax_radius.set(ylim=(0, 0.35), ylabel=r"Particle radius (\unit{\micro\meter})")


ax_forcing.get_legend().set_loc("lower right")

char = iter("abcdefghijklmnopqrstuvwxyz")
for ax in axs.flat:
    ax.set_title("")

    ax.text(
        0.0,
        1.02,
        f"({next(char)})",
        transform=ax.transAxes,
        fontsize="small",
        va="bottom",
        ha="left",
    )
    ax.set_xscale("log")
    ax.set_xlim(0.05, 30)
    if ax in axs[-1, :]:
        ax.set_xlabel("Time (s)")
    else:
        ax.set_xlabel("")


t_quench = res.mixing.t()[res.n_0_index]
t_hom = res.mixing.t()[res.mixing.T_hom_index]
t_subs = res.mixing.t()[res.T_actual_subsat_index]
t_subl = res.mixing.t()[res.mixing.T_subsat_index]
t_obs_end = observable_lifetime(res.optical_depth_results, threshold=TAU_THRESH)[1][1]

EVENTS = [
    (t_quench, "Activation"),
    (t_hom, "Freezing"),
    (t_subs, "Subsaturation"),
    (t_subl, "Sublimation"),
    (t_obs_end, "Observation end"),
]

for ax in axs.flat:
    for t, _ in EVENTS:
        ax.axvline(t, color="#9ecae1", lw=0.6, zorder=0)

for ax in axs[0, :]:  # (ax3, ax6, ax5):                      # top row only
    top = ax.twiny()
    top.set_xscale("log")
    top.set_xlim(ax.get_xlim())
    top.set_xticks([t for t, _ in EVENTS])
    top.set_xticklabels(
        [l for _, l in EVENTS], fontsize=6, rotation=45, ha="left", color="#2171b5"
    )
    top.xaxis.set_minor_locator(plt.NullLocator())
    top.tick_params(length=2, pad=1)
    top.grid(False)


t_eps, tau_rel, tau_frc, eps, kn = timescale_ratio(sim, res)

ax_timescales.plot(
    t_eps, tau_rel, color="#1b7837", lw=LW_REF, label=r"$t_\mathrm{response}$"
)
ax_timescales.plot(
    t_eps, tau_frc, color="#762a83", lw=LW_REF, label=r"$t_\mathrm{dilution}$"
)
ax_timescales.set_yscale("log")
ax_timescales.set_ylabel("Timescale (s)", fontsize="small")
ax_timescales.legend(fontsize="small", loc="lower right")

print(f"eps at subsaturation:  {np.interp(t_subs, t_eps, eps):.3g}")
print(f"eps at sublimation:    {np.interp(t_subl, t_eps, eps):.3g}")
print(f"Knudsen factor range:  {kn.min():.2f} - {kn.max():.2f}")


ax_rh.legend(
    [
        Line2D([0], [0], **STATE),
        Line2D([0], [0], **MIXING),
        Line2D([0], [0], **SAT_I),
        Line2D([0], [0], **SAT_L),
    ],
    ["Plume", "Mixing line", "Ice saturation", "Liquid saturation"],
    loc="upper right",
    ncol=1,
)

fig.savefig("paper/output/fig02_adj.pdf")

# # %%
# %%
