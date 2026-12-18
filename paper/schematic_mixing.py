# %%

# from fastapi import background
# from matplotlib import pyplot as plt
# from numpy import interp
# from scipy import interpolate
# from scipy.datasets import face
# from matplotlib.lines import Line2D
# from transitrails.model import ContrailSimulation, plotting as pl
# from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
# # %%
# sim = ContrailSimulation(T_a=218.0, RHi_a=.3)

# res = sim.run()

# # %%
# fig,  ax_zoomed = plt.subplots(1, figsize=(8.4/2.54, 6/2.54), constrained_layout=True)
# # pl.plot_thermodynamics(res, ax=ax)
# pl.plot_thermodynamics(res, ax=ax_zoomed)
# ax_zoomed.set_xlim(215, 245)
# ax_zoomed.set_ylim(0, 45)
# ax_zoomed.get_legend().remove()

# T_sub = res.T_subs
# pw_sub = res.true_pw_evolution[res.T_actual_subsat_index]
# # ax_zoomed.axvline(T_sub, color='r', ls='-.', lw=1)
# # ax_zoomed.axhline(pw_sub, color='k', ls='--', lw=1)

# # ax.set_title("")
# ax_zoomed.set_title("")

# plt.plot([218, T_sub], [0.3*p_i_0_murphy_koop(218), pw_sub], color='skyblue', lw=1)

# # find the actual tangent to p_i_0 that goes through the point (T_sub, pw_sub)
# def tangent_line(T):
#     p_i_sub = p_i_0_murphy_koop(T_sub)
#     dp_dT = (p_i_0_murphy_koop(T_sub + 0.1) - p_i_0_murphy_koop(T_sub - 0.1)) / 0.2
#     return p_i_sub + dp_dT * (T - T_sub)

# plt.plot([218, 245], [tangent_line(218), tangent_line(245)], color='skyblue', lw=1, label="Subsaturated tangent")

# interp_pw = interpolate.interp1d(res.T, res.true_pw_evolution)
# plt.text(res.T_act, interp_pw(res.T_act), "activation ---", ha='right', va='center', color='black', fontsize=7)
# plt.text(res.T[res.mixing.T_x_index], interp_pw(res.T[res.mixing.T_x_index]), "liquid supersaturation (SAC) ---", ha='right', va='center', color='black', fontsize=7)
# plt.text(res.T[res.mixing.T_hom_index], interp_pw(res.T[res.mixing.T_hom_index]), "freezing ---", ha='right', va='center', color='black', fontsize=7)
# plt.text(res.T_subs, interp_pw(res.T_subs), "--- subsaturation", ha='left', va='center', color='black', fontsize=7)
# plt.legend(handles=
#     [
#         Line2D([0], [0], color='k', ls='--', lw=1, label='Ice saturation'),
#         Line2D([0], [0], color='k', ls=':', lw=1, label='Liquid saturation'),
#         Line2D([0], [0], color='red', lw=1, label="Mixing line"),
#         Line2D([0], [0], color='pink', ls='--', lw=1, label="Modelled plume"),
#         Line2D([0], [0], color='skyblue', lw=1, label="Subsaturated tangent"),
#     ],
#     loc='lower right'

# )

# fig.savefig("paper/extras/schematic.pdf", dpi=300)
# %%# %%
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy import interpolate
from scipy.optimize import brentq
from transitrails.model import ContrailSimulation
from paper.baseline import BASELINE
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop, e_w_murphy_koop


def tangent_from_ambient(T_a, e_amb, bracket=(0.5, 60.0)):
    """Returns (T_touch, slope) for the line from ambient tangent to p_i(T).

    Tangency is a linear-space construction: the chord slope out of the ambient
    point has to equal the local gradient of the saturation curve. This is the
    critical mixing line - a plume with a steeper G than this reaches ice
    supersaturation, a shallower one never does.
    """

    def dp_i(T, h=1e-3):
        return (p_i_0_murphy_koop(T + h) - p_i_0_murphy_koop(T - h)) / (2 * h)

    T_touch = brentq(
        lambda T: (p_i_0_murphy_koop(T) - e_amb) / (T - T_a) - dp_i(T),
        T_a + bracket[0],
        T_a + bracket[1],
    )
    return T_touch, dp_i(T_touch)


LW_STATE, LW_REF, LW_ANNO = 1.4, 0.9, 0.6
STATE = dict(color="k", lw=LW_STATE, ls="-")
MIXING = dict(color="#c0392b", lw=LW_REF, ls="-")
SAT_I = dict(color="0.45", lw=LW_REF, ls="--")
SAT_L = dict(color="0.45", lw=LW_REF, ls=":")
CONSTR = dict(color="#9ecae1", lw=LW_ANNO, ls="-")  # geometric construction
MARK = dict(color="#2171b5", ms=4, mew=0, ls="")  # key points

plt.rcParams.update(
    {
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "font.size": 8,
    }
)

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

T_a, RHi_a = sim.mixing.T_a, sim.mixing.RHi_a
e_amb = RHi_a * p_i_0_murphy_koop(T_a)

fig, ax = plt.subplots(figsize=(8.4 / 2.54, 6.4 / 2.54), constrained_layout=True)
Tg = np.linspace(215, 255, 400)

ax.plot(Tg, p_i_0_murphy_koop(Tg), **SAT_I)
ax.plot(Tg, e_w_murphy_koop(Tg), **SAT_L)
ax.plot(res.T, res.mixing._p_mw_vals, **MIXING)
ax.plot(res.T, res.true_pw_evolution, **STATE)

# --- construction: tangent to p_i drawn from ambient (demoted) ------------
T_sub = res.T_subs
T_touch, dp_dT = tangent_from_ambient(T_a, e_amb)
ax.plot(Tg, e_amb + dp_dT * (Tg - T_a), **CONSTR)

# --- the key points -------------------------------------------------------
T_subl = res.T[res.mixing.T_subsat_index]
e_subl = res.mixing._p_mw_vals[res.mixing.T_subsat_index]
ax.plot([T_a], [e_amb], marker="+", color="0.3", ms=6, mew=1.0, ls="")
# ax.plot([T_sub, T_subl], [e_sub, e_subl], marker='o', **MARK)


ipw = interpolate.interp1d(res.T, res.true_pw_evolution)
LBL = dict(
    fontsize=6.5,
    color="#2171b5",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5),
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5", shrinkA=1, shrinkB=2),
)

for T, txt, dx, dy, ha in [
    (res.T[res.mixing.T_x_index], "liquid supersaturation (SAC)", -3, 0, "right"),
    (res.T_act, "activation", -3, 0, "right"),
    (res.T[res.mixing.T_hom_index], "freezing", -4, 2, "right"),
    (T_sub, "subsaturation", 1, -1, "left"),
]:
    ax.annotate(
        txt, xy=(T, ipw(T)), xytext=(T + dx, ipw(T) + dy), ha=ha, va="center", **LBL
    )
# for T, txt, ha in [
#         (res.T[res.mixing.T_x_index], 'liquid supersaturation (SAC)', 'right'),
#         (res.T_act,                   'activation',       'right'),
#         (res.T[res.mixing.T_hom_index],'freezing',                    'right'),
#         (T_sub,                       'subsaturation',                'left')]:
#     lab = f"{txt} \u2014" if ha == 'right' else f"\u2014 {txt}"
#     ax.text(T, ipw(T), lab, ha=ha, va='center', fontsize=6.5, color='#2171b5', bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=0.5))

ax.annotate(
    "complete\nsublimation",
    xy=(T_subl, e_subl),
    xytext=(T_subl+1, e_subl + 15),
    fontsize=6.5,
    color="#2171b5",
    ha="center",
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5"),
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
)

ax.set(
    xlim=(215, 255),
    ylim=(0, 70),
    xlabel="Temperature (K)",
    ylabel="Water vapour partial pressure (Pa)",
)
ax.legend(
    handles=[
        Line2D([0], [0], **STATE),
        Line2D([0], [0], **MIXING),
        Line2D([0], [0], **SAT_I),
        Line2D([0], [0], **SAT_L),
        Line2D([0], [0], **CONSTR),
    ],
    labels=[
        "Modelled plume",
        "Mixing line",
        "Ice saturation",
        "Liquid saturation",
        "Tangent through ambient",
    ],
    loc="lower right",
)

fig.savefig("paper/output/schematic_rev.pdf", dpi=300)


# %%
T_a, RHi_a = sim.mixing.T_a, sim.mixing.RHi_a
e_amb = RHi_a * p_i_0_murphy_koop(T_a)

fig, ax = plt.subplots(figsize=(8.4 / 2.54, 6.4 / 2.54), constrained_layout=True)
# geometric in (T - T_a), not in T: the log x-axis needs the near-ambient end
# resolved, and geomspace(T_a, 255) is effectively linear over this span.
Tg = T_a + np.geomspace(1e-3, 255 - T_a, 400)

ax.plot(Tg - T_a, p_i_0_murphy_koop(Tg) - e_amb, **SAT_I)
ax.plot(Tg - T_a, e_w_murphy_koop(Tg) - e_amb, **SAT_L)
ax.plot(res.T - T_a, res.mixing._p_mw_vals - e_amb, **MIXING)
ax.plot(res.T - T_a, res.true_pw_evolution - e_amb, **STATE)

# --- construction: tangent to p_i drawn from ambient (demoted) ------------
# It passes through ambient, so in these shifted coordinates it is exactly a
# straight line to the origin, parallel to the mixing line and a factor
# dp_dT / G below it.
T_sub = res.T_subs
T_touch, dp_dT = tangent_from_ambient(T_a, e_amb)
ax.plot(Tg - T_a, dp_dT * (Tg - T_a), **CONSTR)

# --- the key points -------------------------------------------------------
T_subl = res.T[res.mixing.T_subsat_index]
e_subl = res.mixing._p_mw_vals[res.mixing.T_subsat_index]
# ax.plot([0], [0], marker="+", color="0.3", ms=6, mew=1.0, ls="")
# ax.plot([T_sub, T_subl], [e_sub, e_subl], marker='o', **MARK)


ipw = interpolate.interp1d(res.T, res.true_pw_evolution)
LBL = dict(
    fontsize=6.5,
    color="#2171b5",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5),
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5", shrinkA=1, shrinkB=2),
)

for T, txt, dx, dy, ha in [
    (res.T[res.mixing.T_x_index], "liquid supersaturation (SAC)", -3, 0, "right"),
    (res.T_act, "activation", -3, 0, "right"),
    (res.T[res.mixing.T_hom_index], "freezing", -4, 0, "right"),
    (T_sub, "subsaturation", 1, -2, "left"),
]:
    ax.annotate(
        txt, xy=(T, ipw(T)), xytext=(T + dx, ipw(T) + dy), ha=ha, va="center", **LBL
    )
# for T, txt, ha in [
#         (res.T[res.mixing.T_x_index], 'liquid supersaturation (SAC)', 'right'),
#         (res.T_act,                   'activation',       'right'),
#         (res.T[res.mixing.T_hom_index],'freezing',                    'right'),
#         (T_sub,                       'subsaturation',                'left')]:
#     lab = f"{txt} \u2014" if ha == 'right' else f"\u2014 {txt}"
#     ax.text(T, ipw(T), lab, ha=ha, va='center', fontsize=6.5, color='#2171b5', bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=0.5))

ax.annotate(
    "complete\nsublimation",
    xy=(T_subl, e_subl),
    xytext=(T_subl, e_subl + 9),
    fontsize=6.5,
    color="#2171b5",
    ha="center",
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5"),
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
)

ax.set(
    yscale="log",
    xscale="log",
    xlabel="Temperature (K)",
    ylabel="Water vapour partial pressure (Pa)",
    ylim=(0.1, 100),
    xlim=(0.1, 37),
)
ax.legend(
    handles=[
        Line2D([0], [0], **STATE),
        Line2D([0], [0], **MIXING),
        Line2D([0], [0], **SAT_I),
        Line2D([0], [0], **SAT_L),
        Line2D([0], [0], **CONSTR),
    ],
    labels=[
        "Modelled plume",
        "Mixing line",
        "Ice saturation",
        "Liquid saturation",
        "Tangent through ambient",
    ],
    loc="lower right",
)

fig.savefig("paper/output/schematic_rev_log.pdf", dpi=300)


# %%
fig, (ax_lin, ax_log) = plt.subplots(
    1, 2, figsize=(16 / 2.54, 7 / 2.54), constrained_layout=True
)
Tg = np.linspace(215, 255, 400)

ax_lin.plot(Tg, p_i_0_murphy_koop(Tg), **SAT_I)
ax_lin.plot(Tg, e_w_murphy_koop(Tg), **SAT_L)
ax_lin.plot(res.T, res.mixing._p_mw_vals, **MIXING)
ax_lin.plot(res.T, res.true_pw_evolution, **STATE)

# --- construction: tangent to p_i drawn from ambient (demoted) ------------
T_sub = res.T_subs
T_touch, dp_dT = tangent_from_ambient(T_a, e_amb)
ax_lin.plot(Tg, e_amb + dp_dT * (Tg - T_a), **CONSTR)

# --- the key points -------------------------------------------------------
T_subl = res.T[res.mixing.T_subsat_index]
e_subl = res.mixing._p_mw_vals[res.mixing.T_subsat_index]
ax_lin.plot([T_a], [e_amb], marker="+", color="0.3", ms=6, mew=1.0, ls="")
# ax_lin.plot([T_sub, T_subl], [e_sub, e_subl], marker='o', **MARK)


ipw = interpolate.interp1d(res.T, res.true_pw_evolution)
LBL = dict(
    fontsize=6.5,
    color="#2171b5",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5),
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5", shrinkA=1, shrinkB=2),
)

for T, txt, dx, dy, ha in [
    (res.T[res.mixing.T_x_index], "liquid supersaturation (SAC)", -3, 0, "right"),
    (res.T_act, "activation", -3, 0, "right"),
    (res.T[res.mixing.T_hom_index], "freezing", 0, 10, "center"),
    (T_sub, "subsaturation", 2, -2, "left"),
]:
    ax_lin.annotate(
        txt, xy=(T, ipw(T)), xytext=(T + dx, ipw(T) + dy), ha=ha, va="center", **LBL
    )

ax_lin.annotate(
    "complete\nsublimation",
    xy=(T_subl, e_subl),
    xytext=(T_subl, e_subl + 10),
    fontsize=6.5,
    color="#2171b5",
    ha="center",
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5"),
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
)

ax_lin.set(
    xlim=(215, 255),
    ylim=(0, 70),
    xlabel="Temperature (K)",
    ylabel="Water vapour partial pressure (Pa)",
)
# ax_lin.legend(
#     handles=[
#         Line2D([0], [0], **STATE),
#         Line2D([0], [0], **MIXING),
#         Line2D([0], [0], **SAT_I),
#         Line2D([0], [0], **SAT_L),
#         Line2D([0], [0], **CONSTR),
#     ],
#     labels=[
#         "Modelled plume",
#         "Mixing line",
#         "Ice saturation",
#         "Liquid saturation",
#         "Tangent through ambient",
#     ],
#     loc="lower right",
# )


T_a, RHi_a = sim.mixing.T_a, sim.mixing.RHi_a
e_amb = RHi_a * p_i_0_murphy_koop(T_a)

# fig, ax_log = plt.subplots(figsize=(8.4 / 2.54, 6.4 / 2.54), constrained_layout=True)
# geometric in (T - T_a), not in T: the log x-axis needs the near-ambient end
# resolved, and geomspace(T_a, 255) is effectively linear over this span.
Tg = T_a + np.geomspace(1e-3, 255 - T_a, 400)

ax_log.plot(Tg - T_a, p_i_0_murphy_koop(Tg) - e_amb, **SAT_I)
ax_log.plot(Tg - T_a, e_w_murphy_koop(Tg) - e_amb, **SAT_L)
ax_log.plot(res.T - T_a, res.mixing._p_mw_vals - e_amb, **MIXING)
ax_log.plot(res.T - T_a, res.true_pw_evolution - e_amb, **STATE)

# --- construction: tangent to p_i drawn from ambient (demoted) ------------
# It passes through ambient, so in these shifted coordinates it is exactly a
# straight line to the origin, parallel to the mixing line and a factor
# dp_dT / G below it.
T_sub = res.T_subs
T_touch, dp_dT = tangent_from_ambient(T_a, e_amb)
ax_log.plot(Tg - T_a, dp_dT * (Tg - T_a), **CONSTR)

# --- the key points -------------------------------------------------------
T_subl = res.T[res.mixing.T_subsat_index]
e_subl = res.mixing._p_mw_vals[res.mixing.T_subsat_index]
# ax_log.plot([0], [0], marker="+", color="0.3", ms=6, mew=1.0, ls="")
# ax_log.plot([T_sub, T_subl], [e_sub, e_subl], marker='o', **MARK)


ipw = interpolate.interp1d(res.T, res.true_pw_evolution)
LBL = dict(
    fontsize=6.5,
    color="#2171b5",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5),
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5", shrinkA=1, shrinkB=2),
)

for T, txt, dx, dy, ha in [
    (res.T[res.mixing.T_x_index], "liquid supersaturation (SAC)", -3, 0, "right"),
    (res.T_act, "activation", -3, 0, "right"),
    (res.T[res.mixing.T_hom_index], "freezing", -4, 2, "right"),
    (T_sub, "subsaturation", 1, -2, "left"),
]:
    ax_log.annotate(
        txt, xy=(T, ipw(T)), xytext=(T + dx, ipw(T) + dy), ha=ha, va="center", **LBL
    )
# for T, txt, ha in [
#         (res.T[res.mixing.T_x_index], 'liquid supersaturation (SAC)', 'right'),
#         (res.T_act,                   'activation',       'right'),
#         (res.T[res.mixing.T_hom_index],'freezing',                    'right'),
#         (T_sub,                       'subsaturation',                'left')]:
#     lab = f"{txt} \u2014" if ha == 'right' else f"\u2014 {txt}"
#     ax_log.text(T, ipw(T), lab, ha=ha, va='center', fontsize=6.5, color='#2171b5', bbox=dict(facecolor='white', edgecolor='none', alpha=0.5, pad=0.5))

ax_log.annotate(
    "complete\nsublimation",
    xy=(T_subl, e_subl),
    xytext=(T_subl, e_subl + 9),
    fontsize=6.5,
    color="#2171b5",
    ha="center",
    arrowprops=dict(arrowstyle="-", lw=LW_ANNO, color="#2171b5"),
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
)

ax_log.set(
    yscale="log",
    xscale="log",
    xlabel="Temperature above ambient (K)",
    ylabel="Water vapour partial pressure above ambient (Pa)",
    ylim=(0.1, 100),
    xlim=(0.1, 37),
)

# --- secondary plume-age axes ---------------------------------------------
# Both offsets map to age through the mixing law: T - T_a directly via the
# model's t(T), and e - e_amb through the mixing line, e - e_amb = G (T - T_a).
# The y mapping therefore only holds on the mixing line, not after the plume
# departs from it. Interpolated in log-log so it stays valid for hybrid mixing.
order = np.argsort(res.T)
log_dT = np.log(res.T[order] - T_a)
log_t = np.log(res.mixing.t()[order])
G = res.mixing.G


def dT_to_t(dT):
    return np.exp(np.interp(np.log(dT), log_dT, log_t))


def t_to_dT(t):
    return np.exp(np.interp(np.log(t), log_t[::-1], log_dT[::-1]))


sec_x = ax_log.secondary_xaxis(-0.2, functions=(dT_to_t, t_to_dT))
sec_x.set_xlabel("Plume age (s)", labelpad=1)
sec_y = ax_log.secondary_yaxis(
    -0.22, functions=(lambda de: dT_to_t(de / G), lambda t: G * t_to_dT(t))
)
sec_y.set_ylabel("Plume age (s)", labelpad=1)
fig.get_layout_engine().set(wspace=0.08)

ax_log.legend(
    handles=[
        Line2D([0], [0], **STATE),
        Line2D([0], [0], **MIXING),
        Line2D([0], [0], **SAT_I),
        Line2D([0], [0], **SAT_L),
        Line2D([0], [0], **CONSTR),
    ],
    labels=[
        "Modelled plume",
        "Mixing line",
        "Ice saturation",
        "Liquid saturation",
        "Tangent through ambient",
    ],
    loc="upper left",
)

ax_lin.set_title("(a)", loc="left", fontsize="small")
ax_log.set_title("(b)", loc="left", fontsize="small")

fig.savefig("paper/output/schematic_rev_log_and_lin.pdf")
# %%
