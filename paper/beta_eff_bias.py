# %%
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


from paper import model_helpers as H
from transitrails.model.core.parameter_space import ModelledParameterSpace
from transitrails.sac import t_crit_sac

mps = ModelledParameterSpace(
    nvPM_EI=[1e16],
    T_a=np.arange(200, 220, 2),
    RHi_a=[0.2, 0.5, 0.8],
    # beta=[0.9],
    beta=[0.8],
    tau_m=[(60 / 7000) ** (1 / 0.8)],
    mixing_model=["single_stage"],
    # mixing_model=["hybrid"],
    pressure=[30000, 25000, 20000, 15000, 10000],  # Pa
)
mps.simulate_all()

# %%
dfs = []
for tau_thresh in np.arange(0.0, 0.9, 0.4):
    df1 = mps.get_dataframe(
        properties=[
            "t_obs",
            "t_obs_start",
            "t_obs_end",
            "AEIi",
            "tau_max",
            "ri_subs",
            "t_subs",
            "T_act",
            "T_subs",
            "t_mixing_line_subsat",
        ],
        tau_thresh=tau_thresh,
    )
    df1["dT_subl"] = [
        r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps.results
    ]
    df1["G"] = [r.mixing.G for _, r in mps.results]
    df1["T_crit"] = t_crit_sac(df1.T_a, df1.RHi_a, G=df1.G)

    r_obss = []
    for (_, r), t_obs_end in zip(mps.results, df1.t_obs_end):
        if t_obs_end > 0:
            r_obs = np.interp(
                t_obs_end, r.ice_growth_results["time"], r.ice_growth_results["radius"]
            )
        else:
            r_obs = np.nan
        r_obss.append(r_obs)
    df1["r_obs"] = r_obss

    r_subls = []
    for (_, r), t_mixing_line_subsat in zip(mps.results, df1.t_mixing_line_subsat):
        if t_mixing_line_subsat > 0:
            r_obs = np.interp(
                t_mixing_line_subsat,
                r.ice_growth_results["time"],
                r.ice_growth_results["radius"],
            )
        else:
            r_obs = np.nan
        r_subls.append(r_obs)
    df1["r_subl"] = r_subls

    df1["tau_thresh"] = tau_thresh
    dfs.append(df1)


df = pd.concat(dfs, ignore_index=True)
df["delta"] = np.log10(df.t_mixing_line_subsat) - np.log10(df.t_obs_end)

df["ri_subs"] *= 1e6

# %%
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm

df["x"] = np.log10(
    df.pressure
    / p_i_0_murphy_koop(df.T_a)
    / (p_i_0_murphy_koop(df.T_a + df.dT_subl) / p_i_0_murphy_koop(df.T_a) - df.RHi_a)
)
fits = []

for height in [30000, 25000, 20000, 15000, 10000]:
    msk = (df.pressure == height) & (df.t_obs > 0)
    r_max = linregress(
        df[msk][df[msk].tau_thresh == df[msk].tau_thresh.max()].x,
        np.log10(df[msk][df[msk].tau_thresh == df[msk].tau_thresh.max()].t_obs),
    )
    r_min = linregress(
        df[msk][df[msk].tau_thresh == 0.0].x,
        np.log10(df[msk][df[msk].tau_thresh == 0.0].t_obs),
    )
    fits.append((r_min, r_max))

    print(f"[{r_min.slope}, {r_min.intercept}],")
    print(f"[{r_max.slope}, {r_max.intercept}],")
    fig, ax = plt.subplots(figsize=(7 / 2.54, 5 / 2.54))
    plt.scatter(
        df[msk].x,
        np.log10(df[msk].t_obs),
        c=df[msk].tau_thresh,
        s=2,
        linewidths=0,
    )

    xs = np.sort(df[msk].x.unique())
    plt.plot(
        xs,
        r_min.intercept + r_min.slope * xs,
        "k--",
        lw=1,
        label=f"$\\beta_\\text{{eff}} = {1/r_min.slope:.2f}$",
    )
    plt.plot(
        xs,
        r_max.intercept + r_max.slope * xs,
        "k-",
        lw=1,
        label=f"$\\beta_\\text{{eff}} = {1/r_max.slope:.2f}$",
    )
    plt.colorbar(label="Tau threshold")
    plt.xlabel("log(dT subl)")
    plt.ylabel("log(t_obs)")
    plt.legend()
    ax.set(
        # xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
        xlabel="$\\log_{10} \\left(p/e_\\text{i} \\left(\\frac{{e_\\text{{i}}(T_\\text{{subl}})}}{{e_\\text{{i}}(T_\\text{{amb}})}}-RHi\\right)\\right)$",
        ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
        title=f"Model vs. parameter space (height = {height/100} hPa)",
        xlim=(3.5, 7),
        ylim=(-0.2, 2.5),
    )
    fig.show()

msk = df.t_obs > 0
r_max = linregress(
    df[msk][df[msk].tau_thresh == df[msk].tau_thresh.max()].x,
    np.log10(df[msk][df[msk].tau_thresh == df[msk].tau_thresh.max()].t_obs),
)
r_min = linregress(
    df[msk][df[msk].tau_thresh == 0.0].x,
    np.log10(df[msk][df[msk].tau_thresh == 0.0].t_obs),
)
fig, ax = plt.subplots(figsize=(7 / 2.54, 5 / 2.54))
colors = plt.cm.viridis(np.linspace(0, 1, len(df.tau_thresh.unique())))
for thresh in [0.0, 0.4, 0.8]:
    msk = (df.tau_thresh == thresh) & (df.t_obs > 0)
    plt.scatter(
        df[msk].x,
        np.log10(df[msk].t_obs),
        c=colors[np.where(df.tau_thresh.unique() == thresh)[0][0]],
        s=5,
        marker="o",
        linewidths=0,
    )
# plt.scatter(
#     df[msk].x,
#     np.log10(df[msk].t_obs),
#     c=df[msk].tau_thresh,
#     s=2,
#     linewidths=0,
# )
plt.plot(
    [2, 7],
    r_min.intercept + r_min.slope * np.array([2, 7]),
    "k-",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_min.slope:.2f}$",
)
plt.plot(
    [2, 7],
    r_max.intercept + r_max.slope * np.array([2, 7]),
    "k--",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_max.slope:.2f}$",
)

plt.colorbar(
    ScalarMappable(
        cmap=plt.cm.viridis, norm=BoundaryNorm([-0.2, 0.2, 0.6, 1.0], plt.cm.viridis.N)
    ),
    label="Tau threshold",
    ax=ax,
    ticks=[0.0, 0.4, 0.8],
)
plt.xlabel("log(dT subl)")
plt.ylabel("log(t_obs)")
plt.legend()
ax.set(
    # xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
    xlabel="$\\log_{10} \\frac{{p}}{{e_\\text{{subl}} - e_\\text{{amb}}}}$",
    ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
    # title=f"Model vs. parameter space",
    xlim=(2.0, 7),
    ylim=(-1.0, 2.5),
)
fig.savefig("paper/output/fig_mps_sweep.pdf")

# %%
from scipy.optimize import brentq
import numpy as np
from scipy.constants import k as K_B, N_A, R as R_STAR

M_W = 0.018015
M_WATER = M_W / N_A
RHO_I = 917.0
R_V = R_STAR / M_W  # 461.5 J/kg/K
R_AIR = R_STAR / 0.028965
L_S = 2.838e6  # J/kg, sublimation

EPSILON, EI_H2O, CP, QFUEL, ETA, BETA = 0.622, 1.23, 1004.0, 43.2e6, 0.3, 0.8
Q_EXT, D_0, AEI_ICE, N_0 = 2.0, 2.0, 1e16, 60.0


def mixing_gradient(p, ei=EI_H2O, eta=ETA):
    return ei * CP * p / (EPSILON * QFUEL * (1 - eta))


def dei_dT(T):
    """Clausius-Clapeyron gradient of the ice saturation curve, Pa/K."""
    return L_S * p_i_0_murphy_koop(T) / (R_V * T**2)


def c(p, T_a, q_ext=Q_EXT, d_0=D_0, aei_ice=AEI_ICE, ei=EI_H2O, n_0=N_0):
    """Collected prefactor. Weakly varying, not strictly constant: rho_air
    depends on (p, T_a) and aei_ice on aircraft -- both under cube roots."""
    rho_air = p / (R_AIR * T_a)
    return (
        np.pi ** (1 / 3)
        * (0.75 * M_WATER / RHO_I) ** (2 / 3)
        * q_ext
        * d_0
        * (rho_air * aei_ice) ** (1 / 3)
        * (ei / (EPSILON * n_0)) ** (1 / 6)
    )


def _prep(p, T_a, RHi_a, G, ei, eta):
    p, T_a, RHi_a = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (p, T_a, RHi_a))
    )
    G = (
        mixing_gradient(p, ei, eta)
        if G is None
        else np.broadcast_to(np.atleast_1d(np.asarray(G, float)), T_a.shape)
    )
    return p, T_a, RHi_a, G


def tau_ref(p, T_a, RHi_a, G=None, ei=EI_H2O, eta=ETA, **kw):
    """Amplitude scale of the optical thickness -- the linearised ice content
    extrapolated to the sublimation point, where the true tau is zero. NaN
    propagates from dT_threshold for persistent (non-transient) cases."""
    p, T_a, RHi_a, G = _prep(p, T_a, RHi_a, G, ei, eta)

    dT = H.dT_threshold(T_a, RHi_a, de=0.0, G=G)
    T_subl = T_a + dT
    lam = 1.0 - dei_dT(T_subl) / G  # Lambda = f'(de_subl)
    x = p / (G * dT)  # operand, not log
    C = c(p, T_a, ei=ei, **kw)

    out = C * (lam * p / (K_B * T_subl)) ** (2 / 3) * x**-0.5
    return np.where(lam > 0, out, np.nan)


def tau_shape(u, beta=BETA):
    """Dimensionless profile tau(u)/tau_ref. Not an optical thickness."""
    return u ** (beta / 6) * (u ** (-beta) - 1) ** (2 / 3)


def u_obs(
    tau_thresh, p, T_a, RHi_a, G=None, beta=BETA, u_floor=0.15, ei=EI_H2O, eta=ETA, **kw
):
    """Fractional time at threshold crossing. delta = -log10(u_obs).
    NaN where R exceeds the shape function at u_floor: undetectable, or
    outside the range where the linearisation holds. Those are censored."""
    tr = np.atleast_1d(tau_ref(p, T_a, RHi_a, G, ei=ei, eta=eta, **kw))
    tt = np.broadcast_to(np.atleast_1d(np.asarray(tau_thresh, float)), tr.shape)

    R = np.where(tr > 0, tt / tr, np.nan)
    cap = tau_shape(u_floor, beta)
    out = np.full(R.shape, np.nan)

    for i, r in enumerate(R.ravel()):
        if not np.isfinite(r):
            continue
        if r <= 0:
            out.ravel()[i] = 1.0  # perfect observability
        elif r < cap:
            out.ravel()[i] = brentq(
                lambda u: tau_shape(u, beta) - r, u_floor, 1 - 1e-12
            )
    return out


LAMBDA_VIS = 550e-9
M_ICE = 1.31  # refractive index of ice at 550 nm


def q_ext_rayleigh(r, lam=LAMBDA_VIS, m=M_ICE):
    """Small-particle extinction efficiency. Absorption is negligible for
    ice in the visible, so Q_ext = Q_sca. Valid for size parameter <~ 1;
    overestimates beyond that."""
    x = 2 * np.pi * np.asarray(r, float) / lam
    return (8 / 3) * x**4 * np.abs((m**2 - 1) / (m**2 + 2)) ** 2


def r_of_u(
    u, p, T_a, RHi_a, G=None, beta=BETA, ei=EI_H2O, eta=ETA, aei_ice=AEI_ICE, n_0=N_0
):
    """Volume-equivalent crystal radius at dimensionless time u.

    Inverts tau's elimination of r: V_ice is a volume fraction, n_i a number
    concentration, so r = (3 V_ice / 4 pi n_i)^(1/3). Both are evaluated in
    the diluted plume at u, so N cancels except through n_i.
    """
    p, T_a, RHi_a, G = _prep(p, T_a, RHi_a, G, ei, eta)
    u = np.broadcast_to(np.atleast_1d(np.asarray(u, float)), T_a.shape)

    dT = H.dT_threshold(T_a, RHi_a, de=0.0, G=G)
    T_subl = T_a + dT
    lam = 1.0 - dei_dT(T_subl) / G
    de_subl = G * dT

    # condensed volume fraction, linearised about the sublimation point
    f = lam * de_subl * (u ** (-beta) - 1.0)
    v_ice = f / (K_B * T_subl) * (M_WATER / RHO_I)

    # number concentration, diluted from N_subl by u^beta
    rho_air = p / (R_AIR * T_a)
    n_subl = p * ei / (EPSILON * n_0 * de_subl)
    n_i = rho_air * aei_ice / (n_subl * u**beta)

    return np.where(lam > 0, (3 * v_ice / (4 * np.pi * n_i)) ** (1 / 3), np.nan)


def tau_of_u(u, p, T_a, RHi_a, G=None, beta=BETA, q_ext=None, **kw):
    """Optical thickness at u. q_ext=None uses the Rayleigh size dependence;
    pass a float to recover the fixed-Q_ext treatment."""
    if q_ext is None:
        r = r_of_u(u, p, T_a, RHi_a, G, beta, **kw)
        q = q_ext_rayleigh(r)
    else:
        q = q_ext
    tr = tau_ref(p, T_a, RHi_a, G, q_ext=1.0, **kw)  # Q_ext factored out
    return q * tr * tau_shape(u, beta)


def u_obs_variable_q(tau_thresh, p, T_a, RHi_a, G=None, beta=BETA, u_floor=0.05, **kw):
    """As u_obs, but with Q_ext(r(u)) rather than a constant. Solved on the
    same bracket; the steeper u-dependence can admit multiple roots, so
    brentq is only valid where tau is monotonic below the peak."""
    p, T_a, RHi_a, G = _prep(p, T_a, RHi_a, G, None, ETA)
    tt = np.broadcast_to(np.atleast_1d(np.asarray(tau_thresh, float)), T_a.shape)
    out = np.full(T_a.shape, np.nan)

    for i in range(T_a.size):
        args = (p.ravel()[i], T_a.ravel()[i], RHi_a.ravel()[i], G.ravel()[i])

        def g(u):
            return (
                tau_of_u(u, *args, beta=beta, q_ext=None, **kw).item() - tt.ravel()[i]
            )

        try:
            if g(u_floor) * g(1 - 1e-12) < 0:
                out.ravel()[i] = brentq(g, u_floor, 1 - 1e-12)
        except (ValueError, FloatingPointError):
            pass
    return out


def ratio_R(tau_thresh, p, T_a, RHi_a, G=None, **kw):
    """Beta-free collapse variable. Contours of constant R are parallel
    straight lines in the (log x, log t_obs) plane."""
    return tau_thresh / tau_ref(p, T_a, RHi_a, G, **kw)


df["u_obs"] = u_obs(
    tau_thresh=df.tau_thresh.values,
    p=df.pressure.values,
    T_a=df.T_a.values,
    RHi_a=df.RHi_a.values,
    G=None,
    beta=BETA,
    u_floor=0.05,
    ei=EI_H2O,
    eta=ETA,
    q_ext=0.25,
)

msk = df.t_obs > 0
r_max_corr = linregress(
    df[msk][(df[msk].tau_thresh == df[msk].tau_thresh.max()) & df.u_obs.notnull()].x
    + 0.8
    * np.log10(
        df[msk][
            (df[msk].tau_thresh == df[msk].tau_thresh.max()) & df.u_obs.notnull()
        ].u_obs
    ),
    np.log10(
        df[msk][
            (df[msk].tau_thresh == df[msk].tau_thresh.max()) & df.u_obs.notnull()
        ].t_obs
    ),
)
r_min_corr = linregress(
    df[msk][df[msk].tau_thresh == 0.0].x
    + 0.8 * np.log10(df[msk][df[msk].tau_thresh == 0.0].u_obs),
    np.log10(df[msk][df[msk].tau_thresh == 0.0].t_obs),
)

plt.scatter(
    np.log10(10**df.x * df.u_obs**0.8),
    np.log10(df.t_obs),
    c=df.u_obs,
    s=5,
    linewidths=0,
)
plt.plot(
    [2, 7],
    r_min_corr.intercept + r_min_corr.slope * np.array([2, 7]),
    "k-",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_min_corr.slope:.2f}$",
)
plt.plot(
    [2, 7],
    r_max_corr.intercept + r_max_corr.slope * np.array([2, 7]),
    "k--",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_max_corr.slope:.2f}$",
)
plt.ylim(-1, 2.5)
plt.xlim(2, 7)
plt.legend()


fig, (ax, ax_corr) = plt.subplots(1, 2, figsize=(12 / 2.54, 7 / 2.54), sharey=True)
colors = plt.cm.viridis(np.linspace(0, 1, len(df.tau_thresh.unique())))
for thresh in [0.0, 0.4, 0.8]:
    msk = (df.tau_thresh == thresh) & (df.t_obs > 0)
    ax.scatter(
        df[msk].x,
        np.log10(df[msk].t_obs),
        c=colors[np.where(df.tau_thresh.unique() == thresh)[0][0]],
        s=5,
        marker="o",
        linewidths=0,
    )

    ax_corr.scatter(
        df[msk].x + 0.8 * np.log10(df[msk].u_obs),
        np.log10(df[msk].t_obs),
        c=colors[np.where(df.tau_thresh.unique() == thresh)[0][0]],
        s=5,
        linewidths=0,
    )
ax.plot(
    [2, 7],
    r_min.intercept + r_min.slope * np.array([2, 7]),
    "k-",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_min.slope:.2f}$",
)
ax.plot(
    [2, 7],
    r_max.intercept + r_max.slope * np.array([2, 7]),
    "k--",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_max.slope:.2f}$",
)
ax_corr.plot(
    [2, 7],
    r_min_corr.intercept + r_min_corr.slope * np.array([2, 7]),
    "k-",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_min_corr.slope:.2f}$",
)
ax_corr.plot(
    [2, 7],
    r_max_corr.intercept + r_max_corr.slope * np.array([2, 7]),
    "k--",
    lw=0.5,
    label=f"$\\beta_\\text{{eff}} = {1/r_max_corr.slope:.2f}$",
)
plt.colorbar(
    ScalarMappable(
        cmap=plt.cm.viridis, norm=BoundaryNorm([-0.2, 0.2, 0.6, 1.0], plt.cm.viridis.N)
    ),
    label="\(\\tau_\\text{thresh}\)",
    ax=[ax, ax_corr],
    ticks=[0.0, 0.4, 0.8],
    orientation="horizontal",
    shrink=0.5,
    pad=0.1,
)
ax.set(
    # xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
    xlabel="$\\log_{10} \\frac{{p}}{{e_\\text{{subl}} - e_\\text{{amb}}}}$",
    ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
    # title=f"Model vs. parameter space",
    xlim=(2.0, 7),
    ylim=(-1.0, 2.5),
)
ax_corr.set(
    # xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
    xlabel="$\\log_{10} \\frac{{p}}{{e_\\text{{subl}} - e_\\text{{amb}}}} + \\beta \\log_{{10}} u_\\text{{obs}}$",
    # ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
    # title=f"Model vs. parameter space",
    xlim=(2.0, 7),
    ylim=(-1.0, 2.5),
)
ax.legend(loc="lower right")
ax_corr.legend(loc="lower right")
ax.set_title("(a)", loc="left", fontsize="small")
ax_corr.set_title("(b)", loc="left", fontsize="small")
fig.savefig("paper/output/fig_mps_sweep_corr.pdf")
