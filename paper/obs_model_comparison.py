# %%
from string import ascii_lowercase
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress


from paper import model_helpers as H
from paper.sat_lifetimes import SAT_CSV, load_collocations  # Sentinel-2 DryAdvection lifetimes
from transitrails.day_bootstrap import DayBootstrap


from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

refs = [
            # [1.2271094127998614, -4.17712394560802],
            # [0.8510157089101361, -2.905185474793358],
            # [1.2537482088718095, -4.341849982000181],
            # [0.8561575346452049, -3.0338976604452768],
            # [1.267949595307394, -4.44172341028741],
            # [0.830964634926096, -3.0267720629244836],
            # [1.2387959161219078, -4.315775948752297],
            # [0.7100288438487599, -2.5658957285951858],
            # [1.2189410229261217, -4.208910569065829],
            # [0.7065976684426793, -2.718660114300904],
            # [1.2206471144824236, -4.147196584495496],
            [1.2371580913127833, -4.334640147373261],  # 300 hPa, tau_thresh = 0, eta = 0.3 (beta_eff_bias.py)
            # [1.2357010025335209, -4.3264477270274595],  # the same at eta = 0.355
            # [0.8280681685560893, -2.7963172828999747],
            # [1.2443991307678997, -4.297807595787308],
            # [0.830072509442003, -2.910104620586721],
            # [1.2582428203962623, -4.395958876313923],
            # [0.8051221042486882, -2.905798551691947],
            # [1.2301363956018305, -4.275960116335538],
            # [0.686176247321952, -2.454133794022316],
            # [1.2114215779164939, -4.173995778061936],
            # [0.6787094477283572, -2.586941329805408],
            # [0.914316985689016, -3.2232106113585983],
            # [0.6283606722064238, -2.2835647814598135],
            # [0.9359732888627019, -3.348875738167126],
            # [0.6397653582530896, -2.4171330349392406],
            # [0.951192981024315, -3.4379251667268265],
            # [0.6329726855834753, -2.4714529960298037],
            # [0.934118346643709, -3.3541061602174294],
            # [0.5508424693990971, -2.16542800441288],
            # [0.9265533650013107, -3.2893579092686216],
            # [0.5745938686103912, -2.4077286448738002],
        ]  # sets of slope, intercept. in fits of log t ~ intercept + slope * log dT_subl, for the two collocated datasets. see analytical_comparison_diagnostics.py


CSV = SAT_CSV

MAKE_PLOTS = True

# Lifetime window for the beta_eff fits, the inferred-RHi classes and the
# residuals. The 3 s floor is the common floor of Part 1 (paper/bi_exponential.py
# T0): below it SIRTA's counts are still rising, so the cameras do not sample
# the short end fairly. It was 2 s.
FIT_T_MIN = 3.0  # s
FIT_T_MAX = 30.0  # s

# Defaults matching analytical_comparison.analytical_comparison
T_M = 0.01  # s, plume age at which dT == T_eng - T_amb
BETA = 0.3  # dilution exponent, dT ~ t**-beta
T_ENG = 600.0  # K, engine exit temperature
G = 1.64  # Pa/K, mixing-line slope at 250 hPa for eta = 0.3; G_slope gives it at other pressures

# Filters used by the original comparison
RHI_MAX = 999.0
T_MAX = 999.0

TAU_MOD = 0.1  # best fit from analytical_comparison.analytical_comparison
TAU_THRESH = 0.0

G_slope = (
    lambda P, EI=1.23, cp=1004.0, eps=0.622, Q=43.2e6, eta=0.3: EI
    * P
    * cp
    / (eps * Q * (1 - eta))
)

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
Q_EXT, D_0, AEI_ICE, N_0 = 0.7, 2.0, 1e16, 60.0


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
        * (ei / EPSILON) ** (1 / 6)
        * n_0**-0.5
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


# def tau_ref(p, T_a, RHi_a, G=None, ei=EI_H2O, eta=ETA, **kw):
#     """Amplitude scale of the optical thickness -- the linearised ice content
#     extrapolated to the sublimation point, where the true tau is zero. NaN
#     propagates from dT_threshold for persistent (non-transient) cases."""
#     p, T_a, RHi_a, G = _prep(p, T_a, RHi_a, G, ei, eta)

#     dT = H.dT_threshold(T_a, RHi_a, de=0.0, G=G)
#     T_subl = T_a + dT
#     lam = 1.0 - dei_dT(T_subl) / G  # Lambda = f'(de_subl)
#     x = p / (G * dT)  # operand, not log
#     C = c(p, T_a, ei=ei, **kw)

#     out = C * (lam * p / (K_B * T_subl)) ** (2 / 3) * x**-0.5
#     return np.where(lam > 0, out, np.nan)


def tau_ref_of_dT(dT, p, T_a, G=None, ei=EI_H2O, eta=ETA, **kw):
    """tau_ref as a function of the sublimation offset. No RHi anywhere."""
    G = mixing_gradient(p, ei, eta) if G is None else G
    T_subl = T_a + dT
    lam = 1.0 - dei_dT(T_subl) / G
    x = p / (G * dT)
    C = c(p, T_a, ei=ei, **kw)
    out = C * (lam * p / (K_B * T_subl)) ** (2 / 3) * x**-0.5
    return np.where(lam > 0, out, np.nan)


def tau_ref(p, T_a, RHi_a, G=None, ei=EI_H2O, eta=ETA, **kw):
    p, T_a, RHi_a, G = _prep(p, T_a, RHi_a, G, ei, eta)
    return tau_ref_of_dT(
        H.dT_threshold(T_a, RHi_a, de=0.0, G=G), p, T_a, G=G, ei=ei, eta=eta, **kw
    )


def tau_shape(u, beta=BETA):
    """Dimensionless profile tau(u)/tau_ref. Not an optical thickness."""
    return u ** (beta / 6) * (u ** (-beta) - 1) ** (2 / 3)


_LOG_U = np.linspace(-4.0, -1e-9, 4001)
_LOG_R = np.log10(tau_shape(10**_LOG_U, BETA))
_O = np.argsort(_LOG_R)  # tau_shape is monotone decreasing in u


def u_of_R(R):
    R = np.asarray(R, float)
    out = np.full(R.shape, np.nan)
    out[np.isfinite(R) & (R <= 0)] = 1.0
    ok = np.isfinite(R) & (R > 0)
    ok &= np.where(ok, np.log10(np.where(ok, R, 1.0)) <= _LOG_R.max(), False)
    out[ok] = 10 ** np.interp(np.log10(R[ok]), _LOG_R[_O], _LOG_U[_O])
    return out  # NaN = censored, as before


_T_GRID = np.linspace(150.0, 273.15, 20001)
_DEI_GRID = dei_dT(_T_GRID)  # monotone increasing in T


def dT_ceiling(p, T_a, G=None, ei=EI_H2O, eta=ETA):
    """Offset at which the mixing line goes tangent to the ice curve, lam = 0."""
    G = mixing_gradient(p, ei, eta) if G is None else np.asarray(G, float)
    return np.interp(G, _DEI_GRID, _T_GRID) - T_a


def y_of_logdT(log_dT, p, T_a, tau_thresh, G=None, beta=BETA, ei=EI_H2O, eta=ETA, **kw):
    dT = 10.0**log_dT
    G = mixing_gradient(p, ei, eta) if G is None else G
    tr = tau_ref_of_dT(dT, p, T_a, G=G, ei=ei, eta=eta, **kw)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(tr > 0, tau_thresh / tr, np.nan)
    return np.log10(p / (G * dT)) + beta * np.log10(u_of_R(R))


def invert_y(
    y_t, p, T_a, tau_thresh, G=None, beta=BETA, n_grid=257, f_lo=1e-3, f_hi=0.999, **kw
):
    """Returns (log_dT, dy/dlogdT). The second is the conditioning: near 0
    means the observable has saturated and the root is meaningless."""
    y_t, p, T_a, tt = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (y_t, p, T_a, tau_thresh))
    )
    Gv = (
        mixing_gradient(p, kw.get("ei", EI_H2O), kw.get("eta", ETA))
        if G is None
        else np.broadcast_to(np.atleast_1d(G), p.shape)
    )

    s = np.geomspace(f_lo, f_hi, n_grid)
    L = np.log10(dT_ceiling(p, T_a, G=Gv)[:, None] * s[None, :])
    Y = y_of_logdT(
        L, p[:, None], T_a[:, None], tt[:, None], G=Gv[:, None], beta=beta, **kw
    )

    y0, y1, L0, L1 = Y[:, :-1], Y[:, 1:], L[:, :-1], L[:, 1:]
    hit = (
        np.isfinite(y0) & np.isfinite(y1) & (y0 >= y_t[:, None]) & (y1 <= y_t[:, None])
    )

    i, j = np.arange(len(y_t)), np.argmax(hit, axis=1)
    found = hit.any(axis=1)
    a, b, la, lb = y0[i, j], y1[i, j], L0[i, j], L1[i, j]

    w = np.where(a != b, (a - y_t) / (a - b), 0.0)
    return (
        np.where(found, la + w * (lb - la), np.nan),
        np.where(found & (lb != la), (b - a) / (lb - la), np.nan),
    )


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


def ratio_R(tau_thresh, p, T_a, RHi_a, G=None, **kw):
    """Beta-free collapse variable. Contours of constant R are parallel
    straight lines in the (log x, log t_obs) plane."""
    return tau_thresh / tau_ref(p, T_a, RHi_a, G, **kw)


def load_iagos(csv=CSV):
    """Collocations with an annotated lifetime, filtered as in the original script."""
    df = load_collocations(csv)
    df = df[df.lifetime.notnull() & (df.lifetime > 0)].copy()
    # A contrail that runs off the image edge has a truncated lifetime.
    # (A missing flag is kept: not known to be truncated.)
    df = df[df.out_of_frame_flag.ne(True)].copy()
    mask = (
        (df.rhi_iagos < RHI_MAX)
        & (df.air_temperature_iagos < T_MAX)
        & df.rhi_iagos.notna()
        & df.air_temperature_iagos.notna()
    )
    df = df[mask].copy()
    df["log_t_obs"] = np.log10(df.lifetime)
    df["sigma_rhi"] = df.rhi_iagos_error.fillna(df.rhi_iagos_error.median())
    df["sigma_T"] = df.air_temperature_iagos_error.fillna(
        df.air_temperature_iagos_error.median()
    )
    return df


def fmt_ci(ci):
    """A 95% interval as "lo--hi" to two decimals, with math-mode minus signs."""
    lo, hi = ci
    return f"${lo:.2f}$--${hi:.2f}$"


def load_model_sweep(use_cache=False):
    """tau_thresh = 0 lifetimes from the numerical model, on the same sweep as
    paper/beta_eff_bias.py, against log10 p / (e_subl - e_amb)."""
    cache = Path(__file__).parent / "cache" / "mps_sweep_tau0.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)

    from transitrails.model.core.parameter_space import ModelledParameterSpace

    mps = ModelledParameterSpace(
        nvPM_EI=[1e16],
        T_a=np.arange(200, 220, 2),
        RHi_a=[0.2, 0.5, 0.8],
        beta=[0.8],
        tau_m=[(60 / 7000) ** (1 / 0.8)],
        mixing_model=["single_stage"],
        pressure=[30000, 25000, 20000, 15000],  # Pa
    )
    mps.simulate_all()
    df = mps.get_dataframe(properties=["t_obs"], tau_thresh=0.0)
    df["dT_subl"] = [
        r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps.results
    ]
    df["log_x"] = np.log10(
        df.pressure
        / p_i_0_murphy_koop(df.T_a)
        / (p_i_0_murphy_koop(df.T_a + df.dT_subl) / p_i_0_murphy_koop(df.T_a) - df.RHi_a)
    )
    df = df[df.t_obs > 0].copy()
    df["log_t_obs"] = np.log10(df.t_obs)

    cache.parent.mkdir(exist_ok=True)
    df.to_pickle(cache)
    return df


# %%
if __name__ == "__main__":
    from scipy.stats import norm

    results = []

    dfs = [
        {
            "title": "SIRTA vs. ERA5",
            "time_col": "time",
        },
        {
            "title": "COBALT vs. ERA5",
            "time_col": "time",
        },
        {
            "title": "Sentinel-2 vs. IAGOS",
            "time_col": "sensing_time",
        },
    ]
    df = H.load_cameras()  # many more data points


    dfs[0]["df"] = df[(df.source == "SIRTA") & np.isfinite(df.log_t_obs)].copy()
    dfs[0]["df"].rename(columns={"contrail_lifetime_s": "lifetime"}, inplace=True)
    dfs[0]["df"][
        "rhi_iagos_error"
    ] = 0.15  # note: if the errors are too high, the optimiser will favour very high tau, because long lifetimes get censored out of the test, so the model seeks to force down the lifetimes.
    dfs[0]["df"]["air_temperature_iagos_error"] = 1.0
    dfs[0]["df"]["pressure"] *= 100

    dfs[1]["df"] = df[(df.source == "COBALT") & np.isfinite(df.log_t_obs)].copy()
    dfs[1]["df"].rename(columns={"contrail_lifetime_s": "lifetime"}, inplace=True)
    dfs[1]["df"][
        "rhi_iagos_error"
    ] = 0.15  # note: if the errors are too high, the optimiser will favour very high tau, because long lifetimes get censored out of the test, so the model seeks to force down the lifetimes.
    dfs[1]["df"]["air_temperature_iagos_error"] = 1.0
    dfs[1]["df"]["pressure"] *= 100

    dfs[2]["df"] = load_iagos()
    dfs[2]["df"].rename(
        columns={
            "air_temperature_iagos": "t",
            "rhi_iagos": "rhi",
            "air_pressure": "pressure",
        },
        inplace=True,
    )
    dfs[2]["df"]["pressure"]  # hPa -> Pa

    # The same Sentinel-2 cases against ERA5 meteorology instead of IAGOS:
    # fitted and printed (quoted in the text) but not drawn.
    fit_only = [{"title": "Sentinel-2 vs. ERA5", "time_col": "sensing_time"}]
    fit_only[0]["df"] = load_iagos().rename(
        columns={"air_temperature_era5": "t", "rhi_era5": "rhi", "air_pressure": "pressure"}
    )


# %%
if __name__ == "__main__":
    df_model = load_model_sweep()

    fig, axs = plt.subplots(
        1, 3, figsize=(12 / 2.54, 6 / 2.54), sharey=True, layout="constrained"
    )

    for ax, case in [*zip(axs, dfs), *((None, c) for c in fit_only)]:
        df = case["df"]
        # about 2s error in lifetime, based on the spread of collocated lifetimes for the same plume
        s_obs = 4.0
        df["log_t_error"] = s_obs / (df.lifetime * np.log(10))
        df["dt_subl"] = H.dT_threshold(
            df.t,
            df.rhi,
            G=G_slope(df.pressure),
        )
        df["log_dt_subl"] = np.log10(df.dt_subl)

        rng = np.random.default_rng(0)
        M = 1000

        # fit for beta_eff, by ols of log10 lifetime vs log10 dT_subl
        msk = np.isfinite(df.log_dt_subl) & np.isfinite(df.log_t_obs)
        r = linregress(
            df.log_t_obs[msk],
            df.log_dt_subl[
                msk
            ],  # expect errors in dt_subl to be larger than errors in log-lifetime...
        )
        beta_eff = -r.slope
        # print(f"beta_eff={beta_eff:.3f}; beta={1/(1/beta_eff +0.45)}")
        # print(f"rvalue={r.rvalue:.3f}, pvalue={r.pvalue:.3e}, stderr={r.stderr:.3f}")
        # print(f"intercept={r.intercept:.3f}")

        df["u_obs"] = u_obs(
            tau_thresh=TAU_THRESH,
            p=df.pressure.values,
            T_a=df.t.values,
            RHi_a=df.rhi.values,
            G=None,
            beta=BETA,
            u_floor=0.0001,
            ei=EI_H2O,
            eta=ETA,
            q_ext=Q_EXT,
        )

        # fig, ax = plt.subplots(figsize=(6 / 2.54, 5 / 2.54))
        # ax.scatter(
        #     df.log_dt_subl[msk],
        #     df.log_t_obs[msk],
        #     linewidths=0,
        #     s=1,
        #     c="k",
        #     # c=df.altitude[msk],
        #     # bins=(np.linspace(-3, 1, 41), np.linspace(-0.2, 2., 45)),
        #     # cmin=1,
        # )
        # ax.plot(
        #     [r.intercept + r.slope * -0.2, r.intercept + r.slope * 2.5],
        #     [-0.2, 2.5],
        #     "r-",
        # )

        # ax.text(
        #     0.95,
        #     0.95,
        #     f"$\\beta_\\text{{eff}}={beta_eff:.3f}$",
        #     ha="right",
        #     va="top",
        #     transform=ax.transAxes,
        # )
        # ax.set(
        #     xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
        #     ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
        #     title=case["title"],
        #     xlim=(-3, 1),
        #     # xlim=(0, 1),
        #     ylim=(-0.2, 2.5),
        # )
        # fig.show()

        mdl = H.ModelLookup(TAU_MOD)
        df["log_t_mod"] = mdl(df.t.values, df.rhi.values)
        # fig, ax = plt.subplots(figsize=(6 / 2.54, 5 / 2.54))
        # ax.scatter(
        #     df.log_t_obs[msk],
        #     df.log_t_mod[msk],
        #     linewidths=0,
        #     s=1,
        #     c="k",
        # )
        # ax.plot([0, 2.5], [0, 2.5], color="gray", linestyle="--", lw=1)
        # ax.set(
        #     xlabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
        #     ylabel="$\\log_{10} t_\\mathrm{{mod}}$ (s)",
        #     title=case["title"],
        #     xlim=(0, 2.5),
        #     ylim=(0, 2.5),
        # )

        df["x"] = (
            df.pressure.values
            / p_i_0_murphy_koop(df.t.values)
            / (
                p_i_0_murphy_koop(df.t + 10**df.log_dt_subl) / p_i_0_murphy_koop(df.t)
                - df.rhi.values
            )
        )

        msk = msk & (df.x > 0.0) & (df.u_obs.notnull())

        in_window = msk & df.log_t_obs.between(np.log10(FIT_T_MIN), np.log10(FIT_T_MAX))
        log_t_win = df.log_t_obs[in_window].values
        x_win = (
            np.log10(df.x[in_window]) + 0.8 * np.log10(df.u_obs[in_window])
        ).values

        def fit_beta_delta(log_t, x):
            """OLS of the centred x on log t; delta' is the model-minus-fit log t at the median x."""
            med = np.nanmedian(x)
            fit = linregress(log_t, x - med)
            log_t_fit_at_med = -fit.intercept / fit.slope  # fitted log t where x_c = 0
            log_t_model_at_med = refs[0][0] * med + refs[0][1]  # sublimation-point line
            return fit, med, log_t_model_at_med - log_t_fit_at_med

        r, med_x, delta_prime = fit_beta_delta(log_t_win, x_win)
        beta_eff = r.slope

        # 95% CIs from the day-block bootstrap used throughout the manuscript
        times_win = (
            pd.to_datetime(df[case["time_col"]][in_window], format="ISO8601", utc=True)
            .dt.tz_localize(None)
            .values
        )  # naive UTC, so days are UTC calendar days
        bs = DayBootstrap(times_win)
        w_obs = bs.W[:, bs.day_index(times_win)].astype(int)  # (B+1, n)
        reps = np.array(
            [
                (f.slope, dp)
                for f, _, dp in (
                    fit_beta_delta(log_t_win[sel], x_win[sel])
                    for sel in (np.repeat(np.arange(len(w)), w) for w in w_obs)
                )
            ]
        )
        _, beta_ci = DayBootstrap.ci(reps[:, 0])
        _, delta_ci = DayBootstrap.ci(reps[:, 1])
        print(f"rvalue={r.rvalue:.3f}, pvalue={r.pvalue:.3e}, stderr={r.stderr:.3f}")
        print(f"{case['title']}: n_fit={in_window.sum()}, n_days={bs.n_days}, "
              f"beta_eff={beta_eff:.3f} ({beta_ci[0]:.3f}-{beta_ci[1]:.3f}), "
              f"delta_prime={delta_prime:.3f} ({delta_ci[0]:.3f}-{delta_ci[1]:.3f}) "
              f"(factor {10**delta_prime:.2f} in lifetime)")
        if ax is None:  # fit only, no panel
            continue
        from scipy.optimize import curve_fit

        # 2. The specific point you want to force the line through
        x0, y0 = (-0.3, 3.2)

        # 3. Define the constrained linear model
        def constrained_line(x, m):
            return m * (x - x0) + y0

        # 4. Fit the curve to find the optimal slope (m)
        # popt contains the optimized parameters (just 'm' in this case)
        popt, pcov = curve_fit(
            constrained_line,
            df.log_t_obs[msk],
            np.log10(df.x[msk]) + 0.8 * np.log10(df.u_obs[msk]),
        )
        m_optimized = popt[0]

        # 5. Calculate the effective y-intercept (c)
        c_effective = y0 - (m_optimized * x0)

        # fig, ax = plt.subplots(figsize=(6 / 2.54, 5 / 2.54))
        h, x, y = np.histogram2d(
            np.log10(df.x[msk]) + 0.8 * np.log10(df.u_obs[msk]),
            df.log_t_obs[msk],
            bins=(np.linspace(2, 7, 61), np.linspace(-1, 3.0, 61)),
        )
        if ax == axs[2]:
            ax.scatter(
                np.log10(df.x[msk]) + 0.8 * np.log10(df.u_obs[msk]),
                df.log_t_obs[msk],
                linewidths=0,
                s=1,
                c="k",
                label="Observation",
                # alpha=0.5,
                # c=df.pressure.values[msk],
                # cmap="viridis",
                # vmin=15000,
                # vmax=30000,
            )
        else:
            ax.pcolor(
                x,
                y,
                # h.T,
                100 * (h / h.sum(axis=0)).T,
                vmax=15,
                edgecolor="face",
                cmap="Greys",
            )
        ax.text(
            0.95,
            0.05,
            f"$\\beta_\\text{{eff}}={beta_eff:.2f}$ ({fmt_ci(beta_ci)})\n"
            f"$\\delta_\\text{{eff}}={delta_prime:.2f}$ ({fmt_ci(delta_ci)})",
            ha="right",
            va="bottom",
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
        )
        # only over the lifetimes the fit uses
        log_t_line = np.log10([FIT_T_MIN, FIT_T_MAX])
        ax.plot(
            r.intercept + r.slope * log_t_line + med_x,
            log_t_line,
            "r-",
            lw=1,
            zorder=10,
            label="Fit, 3--30 s",
        )
        ax.axhspan(-1, np.log10(FIT_T_MIN), color="lightgray", alpha=0.5, lw=0.0)
        ax.axhspan(np.log10(FIT_T_MAX), 2.5, color="lightgray", alpha=0.5, lw=0.0)
        
        for i, ref in enumerate(refs):
            ax.plot(
                [2, 7],
                [ref[1] + ref[0] * 2, ref[1] + ref[0] * 7],
                ls="-",
                # c=f"C{i//2}",
                c="0.7",
                zorder=4,  # under the numerical-model points, wide enough to show beside them
                lw=1.2,
                label="Analytical model" if i == 0 else None,
            )

        # tau_thresh = 0, so u_obs = 1 and the model needs no x-correction
        ax.scatter(
            df_model.log_x,
            df_model.log_t_obs,
            s=1.2,
            linewidths=0,
            c="C0",
            zorder=5,
            label="Numerical model, $\\tau_\\text{thresh}=0$",
        )

        ax.set(
            ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)" if ax == axs[0] else None,
            xlabel=r"$\log_{10} p/\Delta e_\text{subl}$",
            title=case["title"],
            xlim=(3, 7),
            ylim=(-0.5, 2.3),
        )

        df["log_t_mod_fit"] = (
            # 1 / m_optimized * np.log10(df.x) - c_effective / m_optimized
            refs[0][0] * np.log10(df.x)
            + refs[0][1]
        )
        # fig, ax = plt.subplots(figsize=(6 / 2.54, 5 / 2.54))
        # ax.scatter(
        #     df.log_t_obs[msk],
        #     df.log_t_mod_fit[msk],#-df.log_t_obs[msk],
        #     linewidths=0,
        #     s=1,
        #     c="k",
        # )
        # ax.plot([0, 2.5], [0, 2.5], color="gray", linestyle="--", lw=1)
        # ax.set(
        #     xlabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
        #     ylabel="$\\log_{10} t_\\mathrm{{mod}}$ (s)",
        #     title=case["title"],
        #     xlim=(0, 2.5),
        #     ylim=(-2, 2.),
        # )

        df["x_limit"] = 10 ** ((df.log_t_obs - refs[0][1]) * 1 / refs[0][0])
        df["eamb_limit"] = (
            p_i_0_murphy_koop(df.t + 10**df.log_dt_subl) - df.pressure / df.x_limit
        )
        df["rhi_limit"] = df.eamb_limit / p_i_0_murphy_koop(df.t)

        y_target = r.slope * df.log_t_obs.values + r.intercept + med_x

        # Gv = G_slope(df.pressure.values)  # or mixing_gradient — pick one, see below
        # log_dT, sens = invert_y(
        #     r.slope * df.log_t_obs.values + r.intercept,
        #     df.pressure.values,
        #     df.t.values,
        #     tau_thresh=TAU_THRESH,
        #     G=Gv,
        #     q_ext=0.7,
        # )
        # dT = 10**log_dT
        # df["eamb_inferred"] = p_i_0_murphy_koop(df.t + dT) - Gv * dT
        # df["rhi_inferred"] = df.eamb_inferred / p_i_0_murphy_koop(df.t)

        SIGMA_T = 0.2  # K

        Gv = G_slope(df.pressure.values)
        log_dT, sens = invert_y(
            y_target,
            df.pressure.values,
            df.t.values,
            tau_thresh=TAU_THRESH,
            G=Gv,
            q_ext=Q_EXT,
        )
        dT = 10**log_dT
        ei_a = p_i_0_murphy_koop(df.t.values)
        lam = 1.0 - dei_dT(df.t.values + dT) / Gv

        df["eamb_inferred"] = p_i_0_murphy_koop(df.t.values + dT) - Gv * dT
        df["rhi_inferred"] = df.eamb_inferred / ei_a

        case["msk"] = msk
    pc = axs[0].collections[0]
    pct_max = max(np.nanmax(ax.collections[0].get_array()) for ax in axs[:2])
    plt.colorbar(
        pc,
        ax=axs[:2],
        label="Percentage of lifetimes in \(t_\\text{obs}\) bin",
        orientation="horizontal",
        pad=0.07,
        shrink=0.5,
        anchor=(0.0, 1.0),  # left, leaving room for the legend
        extend="max" if pct_max > pc.norm.vmax else "neither",
    )
    axs[0].set_title("(a)", loc="left", fontsize="small")
    axs[1].set_title("(b)", loc="left", fontsize="small")
    axs[2].set_title("(c)", loc="left", fontsize="small")
    # in the empty space beside the colorbar, clear of the data
    leg = axs[2].legend(
        *axs[2].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(1.0, -0.25),
        ncols=2,
        markerscale=2,
    )
    leg.set_in_layout(False)

    fig.savefig(Path(__file__).parent / "output/fig_obs_model_comparison.pdf")

    df = dfs[2]["df"]
    # df["rhi"] = np.nanmedian(df.rhi.values) * np.ones_like(df.rhi.values)
    # df["rhi"] = np.ones_like(df.rhi.values)
    fig, (axs_inferred) = plt.subplots(
        2,
        2,
        figsize=(12 / 2.54, 12 / 2.54),
        layout="compressed",  # sharey=True, sharex=True
    )
    axs_inferred[0, 0].scatter(df.rhi, df.rhi_era5, linewidths=0, c="k", s=5)
    axs_inferred[0, 0].plot([-0.1, 1.2], [-0.1, 1.2], "r-", lw=1)
    axs_inferred[0, 0].set(
        aspect="equal",
        ylabel="RHi (ERA5)",
        xlabel="RHi (IAGOS)",
        ylim=(-0.1, 1.2),
        xlim=(-0.1, 1.2),
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )

    too_short = (df.rhi_inferred <= 0) | (10**df.log_t_obs < FIT_T_MIN)
    too_long = df.rhi_inferred.isnull() | (10**df.log_t_obs > FIT_T_MAX)
    nonzero = ~(too_short | too_long)
    axs_inferred[0, 1].scatter(
        df.rhi[nonzero], df.rhi_inferred[nonzero], linewidths=0, c="k", s=5
    )
    axs_inferred[0, 1].plot([-0.1, 1.2], [-0.1, 1.2], "r-", lw=1)
    axs_inferred[0, 1].set(
        aspect="equal",
        ylabel="RHi (Satellite observation-inferred)",
        xlabel="RHi (IAGOS)",
        ylim=(-0.1, 1.2),
        xlim=(-0.1, 1.2),
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )
    axs_inferred[0, 1].scatter(
        df.rhi[too_short],
        rng.uniform(-0.08, 0, size=np.sum(too_short)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[0, 1].scatter(
        df.rhi[too_long],
        rng.uniform(1.0, 1.08, size=np.sum(too_long)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )

    axs_inferred[0, 1].text(
        0.98,
        0.12,
        f"{np.sum(too_long)} contrail too long ({np.mean(too_long)*100:.1f}\%)\n{np.sum(too_short)} contrails too short ({np.mean(too_short)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[0, 1].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    # axs_limit[0].remove()
    # less_than_era = df.rhi_limit < df.rhi_era5 + 0.1

    # axs_limit[1].scatter(
    #     df[~less_than_era].rhi, df[~less_than_era].rhi_limit, linewidths=0, c="k", s=5
    # )
    # axs_limit[1].scatter(
    #     df[less_than_era].rhi, df[less_than_era].rhi_limit, linewidths=0, c="0.75", s=5
    # )
    # axs_limit[1].plot([-0.1, 1.2], [-0.1, 1.2], color="gray", linestyle="-", lw=1)
    # axs_limit[1].set(
    #     aspect="equal",
    #     ylabel="RHi (Observation-inferred)",
    #     xlabel="RHi (IAGOS)",
    #     ylim=(-0.3, 1),
    # )
    # fig.show()
    # df = pd.concat([dfs[0]["df"], dfs[1]["df"]])
    df = dfs[0]["df"]
    # df["rhi"] = np.nanmedian(df.rhi.values) * np.ones_like(df.rhi.values)
    # df["rhi"] = np.ones_like(df.rhi.values)

    axs_inferred[1, 0].hist2d(
        df.rhi,
        df.rhi_inferred,
        bins=(np.linspace(0, 1.2, 31), np.linspace(0.0, 1.2, 31)),
        cmin=1,
        cmap="Greys",
        vmin=0,
        vmax=35,
    )

    too_short = (df.rhi_inferred <= 0) | (10**df.log_t_obs < FIT_T_MIN)
    too_long = df.rhi_inferred.isnull() | (10**df.log_t_obs > FIT_T_MAX)
    nonzero = ~(too_short | too_long)
    axs_inferred[1, 0].scatter(
        df.rhi[too_short],
        np.zeros_like(df.rhi[too_short])
        + rng.uniform(-0.08, 0, size=np.sum(too_short)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 0].scatter(
        df.rhi[too_long],
        rng.uniform(1.0, 1.08, size=np.sum(too_long)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 0].text(
        0.98,
        0.12,
        f"{np.sum(too_long)} contrails too long ({np.mean(too_long)*100:.1f}\%)\n{np.sum(too_short)} contrails too short ({np.mean(too_short)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[1, 0].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    axs_inferred[1, 0].plot([-0.1, 1.2], [-0.1, 1.2], "r-", lw=1)
    axs_inferred[1, 0].set(
        aspect="equal",
        ylabel="RHi (SIRTA observation-inferred)",
        xlabel="RHi (ERA5)",
        ylim=(-0.1, 1.2),
        xlim=(-0.1, 1.2),
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
    )

    # plt.colorbar(
    #     axs_inferred[1, 0].collections[0],
    #     ax=axs_inferred[1, 0],
    #     label="Number of observed contrails",
    #     pad=0.07,
    #     shrink=0.6,
    # )

    df = dfs[1]["df"]
    axs_inferred[1, 1].hist2d(
        df.rhi,
        df.rhi_inferred,
        bins=(np.linspace(0, 1.2, 31), np.linspace(0.0, 1.2, 31)),
        cmin=1,
        cmap="Greys",
        vmin=0,
        vmax=35,
    )

    too_short = (df.rhi_inferred <= 0) | (10**df.log_t_obs < FIT_T_MIN)
    too_long = df.rhi_inferred.isnull() | (10**df.log_t_obs > FIT_T_MAX)
    nonzero = ~(too_short | too_long)
    axs_inferred[1, 1].scatter(
        df.rhi[too_short],
        np.zeros_like(df.rhi[too_short])
        + rng.uniform(-0.08, 0, size=np.sum(too_short)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 1].scatter(
        df.rhi[too_long],
        rng.uniform(1.0, 1.08, size=np.sum(too_long)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 1].text(
        0.98,
        0.12,
        f"{np.sum(too_long)} contrails too long ({np.mean(too_long)*100:.1f}\%)\n{np.sum(too_short)} contrails too short ({np.mean(too_short)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[1, 1].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    axs_inferred[1, 1].plot([-0.1, 1.2], [-0.1, 1.2], "r-", lw=1)
    axs_inferred[1, 1].set(
        aspect="equal",
        ylabel="RHi (COBALT observation-inferred)",
        xlabel="RHi (ERA5)",
        xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        xlim=(-0.1, 1.2),
        ylim=(-0.1, 1.2),
    )

    # Shared colour limit with headroom above the busiest bin of either camera
    # panel (was a fixed vmax=35, which the data reached).
    counts_max = max(
        float(np.nanmax(ax.collections[0].get_array())) for ax in axs_inferred[1, :]
    )
    vmax = 10 * np.ceil(1.2 * counts_max / 10)
    for ax in axs_inferred[1, :]:
        ax.collections[0].set_clim(0, vmax)
    print(f"RHI-PANEL max bin count {counts_max:.0f}, colour limit {vmax:.0f}")
    plt.colorbar(
        axs_inferred[1, 1].collections[0],
        ax=axs_inferred[1, :],
        label="Number of observed contrails",
        pad=0.07,
        shrink=0.6,
        orientation="horizontal",
    )

    it_char = iter(ascii_lowercase)
    for ax in axs_inferred.flatten():
        ax.set_title(f"({next(it_char)})", loc="left", fontsize="small")
    # plt.colorbar(
    # axs_limit[2].collections[0],
    # ax=axs_limit[2],
    # label="Number of lifetimes",
    # pad=0.07,
    # shrink=0.6,
    # )
    fig.show()

    df["rhi_inferred"] = np.where(df["rhi_inferred"] < 0, np.nan, df["rhi_inferred"])
    mae = np.nanmean(np.abs(df.rhi_inferred - df.rhi))
    rmse = np.sqrt(np.nanmean((df.rhi_inferred - df.rhi) ** 2))
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    def score(pred, truth):
        e = (pred - truth).values
        e = e[np.isfinite(e)]
        p16, p50, p84 = np.percentile(e, [16, 50, 84])
        return dict(
            n=len(e), bias=p50, medae=np.median(np.abs(e)), spread=0.5 * (p84 - p16)
        )

    print(
        *[
            f"{k}: {v}\n"
            for k, v in score(
                df[df.rhi_inferred > 0.8].rhi_inferred, df[df.rhi_inferred > 0.8].rhi
            ).items()
        ]
    )

    def to_x(rhi, t, p):
        dt = H.dT_threshold(t, rhi, G=G_slope(p))
        return (
            p
            / p_i_0_murphy_koop(t)
            / (p_i_0_murphy_koop(t + dt) / p_i_0_murphy_koop(t) - rhi)
        )

    score(np.log10(to_x(df.rhi_inferred, df.t, df.pressure)), np.log10(df.x))

    fig.savefig(Path(__file__).parent / "output/fig_obs_inferred_rhi.pdf", dpi=400)

    df = dfs[2]["df"]

    df["eamb"] = df.rhi * p_i_0_murphy_koop(df.t)
    df["eamb_era5"] = df.rhi_era5 * p_i_0_murphy_koop(df.t)

    fig, (axs_inferred) = plt.subplots(
        2,
        2,
        figsize=(12 / 2.54, 12 / 2.54),
        layout="compressed",  # sharey=True, sharex=True
    )
    axs_inferred[0, 0].scatter(df.eamb, df.eamb_era5, linewidths=0, c="k", s=5)
    axs_inferred[0, 0].plot([-0.01, 10], [-0.01, 10], "r-", lw=0.5)
    axs_inferred[0, 0].set(
        aspect="equal",
        ylabel="$e_\\text{amb}$ (ERA5)",
        xlabel="$e_\\text{amb}$ (IAGOS)",
        yscale="log",
        xscale="log",
        xlim=(1e-2, 10),
        ylim=(10**-2.3, 10**1),
    )

    nonzero = ~(df.eamb_inferred <= 0)
    axs_inferred[0, 1].scatter(
        df.eamb[nonzero], df.eamb_inferred[nonzero], linewidths=0, c="k", s=5
    )
    axs_inferred[0, 1].text(
        0.98,
        0.12,
        f"{np.sum(~nonzero)} invalid contrails ({np.mean(~nonzero)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[0, 1].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    axs_inferred[0, 1].plot([-0.01, 10], [-0.01, 10], "r-", lw=1)
    axs_inferred[0, 1].set(
        aspect="equal",
        ylabel="$e_\\text{amb}$ (Observation-inferred)",
        xlabel="$e_\\text{amb}$ (IAGOS)",
        yscale="log",
        xscale="log",
        xlim=(1e-2, 10),
        ylim=(10**-2.3, 10**1),
    )
    axs_inferred[0, 1].scatter(
        df.eamb[~nonzero],
        rng.uniform(-0.08, 0, size=np.sum(~nonzero)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    # axs_limit[0].remove()
    # less_than_era = df.eamb_limit < df.eamb_era5 + 0.1

    # axs_limit[1].scatter(
    #     df[~less_than_era].eamb, df[~less_than_era].eamb_limit, linewidths=0, c="k", s=5
    # )
    # axs_limit[1].scatter(
    #     df[less_than_era].eamb, df[less_than_era].eamb_limit, linewidths=0, c="0.75", s=5
    # )
    # axs_limit[1].plot([-0.01, 10], [-0.01, 10], color="gray", linestyle="-", lw=1)
    # axs_limit[1].set(
    #     aspect="equal",
    #     ylabel="eamb (Observation-inferred)",
    #     xlabel="eamb (IAGOS)",
    #     ylim=(-0.3, 1),
    # )
    # fig.show()
    # df = pd.concat([dfs[0]["df"], dfs[1]["df"]])
    df = dfs[0]["df"]
    rng = np.random.default_rng(0)
    df["eamb"] = df.rhi * p_i_0_murphy_koop(df.t)
    axs_inferred[1, 0].hist2d(
        df.eamb,
        df.eamb_inferred,
        # bins=(np.linspace(0, 1.2, 31), np.linspace(0.0, 1.2, 31)),
        bins=np.logspace(-2, 1, 61),
        cmin=1,
        cmap="Greys",
        vmin=0,
        vmax=35,
    )
    nonzero = ~(df.eamb_inferred <= 0)
    axs_inferred[1, 0].scatter(
        df.eamb[~nonzero],
        np.zeros_like(df.eamb[~nonzero])
        + 10 ** rng.uniform(-2.3, -2.0, size=np.sum(~nonzero)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 0].text(
        0.98,
        0.12,
        f"{np.sum(~nonzero)} invalid contrails ({np.mean(~nonzero)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[1, 0].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    axs_inferred[1, 0].plot([-0.01, 10], [-0.01, 10], "r-", lw=1)
    axs_inferred[1, 0].set(
        aspect="equal",
        ylabel="$e_\\text{amb}$ (Observation-inferred)",
        xlabel="$e_\\text{amb}$ (ERA5)",
        yscale="log",
        xscale="log",
        ylim=(10**-2.3, 10**1),
        # ylim=(-0.1, 1.2),
        # xlim=(-0.1, 1.2),
    )

    # plt.colorbar(
    #     axs_inferred[1, 0].collections[0],
    #     ax=axs_inferred[1, 0],
    #     label="Number of observed contrails",
    #     pad=0.07,
    #     shrink=0.6,
    # )

    df = dfs[1]["df"]
    # df['rhi'] = rng.permutation(df['rhi'].values)
    # df["rhi"] = np.nanmedian(df.rhi.values) * np.ones_like(df.rhi.values)
    # df["rhi"] = np.ones_like(df.rhi.values)
    df["eamb"] = df.rhi * p_i_0_murphy_koop(df.t)
    axs_inferred[1, 1].hist2d(
        df.eamb,
        df.eamb_inferred,
        bins=np.logspace(-2, 1, 61),
        cmin=1,
        cmap="Greys",
        vmin=0,
        vmax=35,
    )
    nonzero = ~(df.eamb_inferred <= 0)
    axs_inferred[1, 1].scatter(
        df.eamb[~nonzero],
        np.zeros_like(df.eamb[~nonzero])
        + 10 ** rng.uniform(-2.3, -2.0, size=np.sum(~nonzero)),
        facecolors="none",
        edgecolors="k",
        linewidths=0.2,
        s=1,
    )
    axs_inferred[1, 1].text(
        0.98,
        0.12,
        f"{np.sum(~nonzero)} invalid contrails ({np.mean(~nonzero)*100:.1f}\%)",
        ha="right",
        va="bottom",
        transform=axs_inferred[1, 1].transAxes,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        fontsize="small",
    )
    axs_inferred[1, 1].plot([-0.01, 10], [-0.01, 10], "r-", lw=0.5)
    axs_inferred[1, 1].set(
        aspect="equal",
        ylabel="$e_\\text{amb}$ (Observation-inferred)",
        xlabel="$e_\\text{amb}$ (ERA5)",
        yscale="log",
        xscale="log",
        ylim=(10**-2.3, 10**1),
        # xlim=(-0.1, 1.2),
        # ylim=(-0.1, 1.2),
    )

    plt.colorbar(
        axs_inferred[1, 1].collections[0],
        ax=axs_inferred[1, :],
        label="Number of observed contrails",
        pad=0.07,
        shrink=0.6,
        orientation="horizontal",
    )

    it_char = iter(ascii_lowercase)
    for ax in axs_inferred.flatten():
        ax.set_title(f"({next(it_char)})", loc="left", fontsize="small")
    # plt.colorbar(
    # axs_limit[2].collections[0],
    # ax=axs_limit[2],
    # label="Number of lifetimes",
    # pad=0.07,
    # shrink=0.6,
    # )
    fig.show()

    df["eamb_inferred"] = np.where(df["eamb_inferred"] < 0, np.nan, df["eamb_inferred"])
    mae = np.nanmean(np.abs(df.eamb_inferred - df.eamb))
    rmse = np.sqrt(np.nanmean((df.eamb_inferred - df.eamb) ** 2))
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    def score(pred, truth):
        e = (pred - truth).values
        e = e[np.isfinite(e)]
        p16, p50, p84 = np.percentile(e, [16, 50, 84])
        return dict(
            n=len(e), bias=p50, medae=np.median(np.abs(e)), spread=0.5 * (p84 - p16)
        )

    print(
        *[
            f"{k}: {v}\n"
            for k, v in score(
                df[df.eamb_inferred > 0.8].eamb_inferred,
                df[df.eamb_inferred > 0.8].eamb,
            ).items()
        ]
    )

    def to_x(eamb, t, p):
        dt = H.dT_threshold(t, eamb, G=G_slope(p))
        return (
            p
            / p_i_0_murphy_koop(t)
            / (p_i_0_murphy_koop(t + dt) / p_i_0_murphy_koop(t) - eamb)
        )

    score(np.log10(to_x(df.eamb_inferred, df.t, df.pressure)), np.log10(df.x))

    # %%
    def skill(df, log_space=False, era5=False):
        # df["rhi_rand"] = rng.permutation(df["rhi"].values)
        df["rhi_rand"] = np.nanmedian(df["rhi"].values) * np.ones_like(df.rhi.values)
        df["eamb_rand"] = df.rhi_rand * p_i_0_murphy_koop(df.t)

        # median absolute error of inferred vs. true eamb
        f_metric = lambda pred, truth: np.nanmedian(np.abs(pred - truth))
        # rmse of inferred vs. true eamb
        # f_metric = lambda pred, truth: np.sqrt(np.nanmean((pred - truth) ** 2))
        # mean absolute error of inferred vs. true eamb
        # f_metric = lambda pred, truth: np.nanmean(np.abs(pred - truth))

        # pred = df.eamb_inferred.values
        # if era5:
        # pred = df.eamb_era5.values
        # truth = df.eamb.values
        # truth_rand = df.eamb_rand.values

        pred = df.rhi_inferred.values
        if era5:
            pred = df.rhi_era5.values
        truth = df.rhi.values
        truth_rand = df.rhi_rand.values

        if log_space:
            pred = np.log10(pred)
            truth = np.log10(truth)
            truth_rand = np.log10(truth_rand)

        metric = f_metric(pred, truth)
        metric_rand = f_metric(pred, truth_rand)
        # Standard no-skill baseline: always predict the median RHi of the
        # sample (in-sample median, so if anything flattering to the baseline).
        metric_clim = f_metric(truth_rand, truth)

        return metric, metric_rand, metric_clim

    # def f_metric(pred, truth, log_space=False):
    #     if log_space:
    #         pred = np.log10(pred)
    #         truth = np.log10(truth)
    #     resid = pred - truth
    #     return np.median(np.abs(resid)[np.isfinite(resid)])

    # def bootstrap_baseline(df, n_boot=1000, rng=None, log_space=False):
    #     """Build a distribution of the random-permutation baseline metric."""
    #     if rng is None:
    #         rng = np.random.default_rng()

    #     pred = df["eamb_inferred"].values
    #     rhi = df["rhi"].values
    #     p_i0 = p_i_0_murphy_koop(df["t"])  # fixed, precompute once

    #     metric_rand_boot = np.empty(n_boot)
    #     for i in range(n_boot):
    #         rhi_rand = rng.permutation(rhi)
    #         eamb_rand = rhi_rand * p_i0
    #         metric_rand_boot[i] = f_metric(pred, eamb_rand, log_space=log_space)

    #     return metric_rand_boot

    # def skill(df, n_boot=1000, rng=None, log_space=False):
    #     if rng is None:
    #         rng = np.random.default_rng()

    #     pred = df["eamb_inferred"].values
    #     truth = df["eamb"].values
    #     metric = f_metric(pred, truth, log_space=log_space)

    #     metric_rand_boot = bootstrap_baseline(
    #         df, n_boot=n_boot, rng=rng, log_space=log_space
    #     )

    #     return metric.item(), np.median(metric_rand_boot)

    skill_era5 = skill(dfs[2]["df"], era5=True)
    print(
        f"ERA5: mean abs error of inferred vs. true eamb:",
        f"\t{skill_era5[0]:.3f}, vs. random: {skill_era5[1]:.3f}",
        f"\t{(skill_era5[1] - skill_era5[0]) / skill_era5[1] * 100:.1f}% improvement",
        sep="\n",
    )

    for df_dict in dfs:
        d = df_dict["df"]
        m = df_dict["msk"] & (d["eamb_inferred"] > 0) & (d["eamb"] > 0)

        metric, metric_rand, metric_clim = skill(d[m])
        print(
            f"{df_dict['title']}: mean abs error of inferred vs. true eamb:",
            f"\t{metric:.3f}, vs. random: {metric_rand:.3f}",
            f"\t{(metric_rand - metric) / metric_rand * 100:.1f}% improvement",
            sep="\n",
        )
        # Skill against climatology, on the lifetimes the fit covers only
        # (in-sample: the fit is trained on these same cases).
        mw = m & d.log_t_obs.between(np.log10(FIT_T_MIN), np.log10(FIT_T_MAX))
        r_w, _, c_w = skill(d[mw])
        print(
            f"\tSKILL {df_dict['title']} ({FIT_T_MIN:g}-{FIT_T_MAX:g} s, n={int(mw.sum())}): "
            f"median |RHi error| retrieval {r_w:.3f} vs climatology (always median RHi) "
            f"{c_w:.3f}: skill {(1 - r_w / c_w) * 100:+.1f}%"
        )
        if d is dfs[2]["df"]:
            e5, _, e5_clim = skill(d[mw], era5=True)
            print(
                f"\tSKILL ERA5 on the same Sentinel-2 cases (n={int(mw.sum())}): "
                f"{e5:.3f} vs climatology {e5_clim:.3f}: "
                f"skill {(1 - e5 / e5_clim) * 100:+.1f}%"
            )

        # spearman rank correlation
        from scipy.stats import spearmanr

        rho, pval = spearmanr(d[m]["eamb_inferred"], d[m]["eamb"])
        print(f"\tSpearman rank correlation (eamb): rho={rho:.3f}, p-value={pval:.3e}")
        rho, pval = spearmanr(d[m]["rhi_inferred"], d[m]["rhi"])
        print(f"\tSpearman rank correlation (rhi): rho={rho:.3f}, p-value={pval:.3e}")

    fig.savefig(Path(__file__).parent / "output/fig_obs_inferred_eamb.pdf", dpi=400)
# %%
if __name__ == "__main__":

    df = dfs[2]["df"]
    # Same cases as the beta_eff fit and the SKILL lines: msk drops the
    # IAGOS-supersaturated cases (no dT_subl), which the inversion would
    # otherwise still retrieve from t_obs, p and T alone.
    acceptable = (
        dfs[2]["msk"]
        & (df.rhi_inferred > 0)
        & (df.rhi_era5 > 0)
        & (df.rhi > 0)
        & df.log_t_obs.between(np.log10(FIT_T_MIN), np.log10(FIT_T_MAX))
    )

    res = df.rhi_inferred[acceptable] - df.rhi[acceptable]
    res_era5 = df.rhi_era5[acceptable] - df.rhi[acceptable]
    sig_res = np.var(res)
    sig_era5 = np.var(res_era5)
    res_avg = (df.rhi_era5 / sig_era5 + df.rhi_inferred / sig_res) / (
        1 / sig_res + 1 / sig_era5
    ) - df.rhi

    # fig, axs = plt.subplots(2, figsize=(8/2.54, 8/2.54), layout='compressed')
    fig, axs = plt.subplot_mosaic(
        [[0, 3], [1, 3], [2, 3]],
        figsize=(14 / 2.54, 8 / 2.54),
        layout="constrained",
        gridspec_kw={"wspace": 0.04, "hspace":0.0},
    )
    res.plot.hist(histtype="step", range=(-1, 1), bins=40, ax=axs[0], color="k")
    res_era5.plot.hist(histtype="step", range=(-1, 1), bins=40, ax=axs[1], color="k")
    res_avg.plot.hist(histtype='step', range=(-1, 1), bins=40, ax=axs[2], color='k')

    axs[0].axvline(res.median(), color="k", label="Median")
    axs[0].axvline(
        res.quantile(0.25), color="k", ls="--", lw=1, label="25th/75th percentile"
    )
    axs[0].axvline(res.quantile(0.75), color="k", ls="--", lw=1)
    axs[0].axvline(
        res.quantile(0.05), color="k", ls=":", lw=1, label="5th/95th percentile"
    )
    axs[0].axvline(res.quantile(0.95), color="k", ls=":", lw=1)

    axs[1].axvline(res_era5.median(), color="k")
    axs[1].axvline(res_era5.quantile(0.05), color="k", ls=":", lw=1)
    axs[1].axvline(res_era5.quantile(0.95), color="k", ls=":", lw=1)
    axs[1].axvline(res_era5.quantile(0.25), color="k", ls="--", lw=1)
    axs[1].axvline(res_era5.quantile(0.75), color="k", ls="--", lw=1)

    axs[2].axvline(res_avg.median(), color='k')
    axs[2].axvline(res_avg.quantile(0.05), color='k', ls=':', lw=1)
    axs[2].axvline(res_avg.quantile(0.95), color='k', ls=':', lw=1)
    axs[2].axvline(res_avg.quantile(0.25), color='k', ls='--', lw=1)
    axs[2].axvline(res_avg.quantile(0.75), color='k', ls='--', lw=1)

    axs[0].set_xlabel("Inferred RHi error vs. IAGOS")
    axs[1].set_xlabel("ERA5 RHi error vs. IAGOS")
    axs[2].set_xlabel("Combined RHi error vs. IAGOS")

    axs[0].set(
        xlim=(-.75, .75),
        ylim=(0, 25),
        )
    axs[1].set(
        xlim=(-.75, .75),
        ylim=(0, 25),
        )
    axs[2].set(
        xlim=(-.75, .75),
        ylim=(0, 25),
        )

    axs[3].scatter(res_era5, res, s=10, linewidths=0, color="k")
    axs[3].set_aspect("equal")

    axs[3].set(
        xlim=(-1, 1),
        ylim=(-1, 1),
        ylabel="Inferred RHi error vs. IAGOS",
        xlabel="ERA5 RHi error vs. IAGOS",
    )
    r = linregress(res[res.notnull()], res_era5[res.notnull()])
    axs[3].text(
        0.95,
        0.05,
        f"{res.notnull().sum()} observations\n$R^2 = {r.rvalue**2:.2f}$",
        transform=axs[3].transAxes,
        ha="right",
        va="bottom",
    )
    axs[0].legend(loc="upper right", fontsize='x-small')
    axs[0].set_title("(a)", loc="left", fontsize="small")
    axs[1].set_title("(b)", loc="left", fontsize="small")
    axs[2].set_title("(c)", loc="left", fontsize="small")
    axs[3].set_title("(d)", loc="left", fontsize="small")

    print(f"res, era5, avg: {sig_res, sig_era5, np.var(res_avg)}")
    print(
        f"RESID n={int(acceptable.sum())}: error variance retrieval {sig_res:.4f}, "
        f"ERA5 {sig_era5:.4f}, combined {np.nanvar(res_avg[acceptable]):.4f}; "
        f"R^2(retrieval resid, ERA5 resid) = {np.corrcoef(res, res_era5)[0, 1] ** 2:.2f}"
    )
    fig.savefig(Path(__file__).parent / "output/fig_residual_plot.pdf", dpi=400)
# %%

# %%

# %%

# %%

# Synthetic-data check; guarded so the module can be imported.
if __name__ == "__main__":
    # seem feasible.
    sigma_rhi = 0.15
    tau_obs = 0#0.3
    sigma_tau = 0#0.1
    sigma_t_obs = 0#4.0
    sigma_t_obs = 4.0
    t_min = 0#.8
    u_obs_sim=0.6

    desc = f"\(\\tau_\\text{{thresh}}={tau_obs}\pm{sigma_tau}\); \(\sigma_\\text{{RHi}}=\pm{sigma_rhi}\); \(\sigma_t=-{sigma_t_obs}\)"

    n_synth = 10000
    rhi = rng.uniform(0, 1.0, n_synth)
    t = rng.uniform(200, 230, n_synth)
    p = rng.uniform(18000, 30000, n_synth)
    dt_subl = H.dT_threshold(t, rhi, G=G_slope(p))

    x_true = p / (
        p_i_0_murphy_koop(t) * (p_i_0_murphy_koop(t + dt_subl) / p_i_0_murphy_koop(t) - rhi)
    )
    # log_t_obs = 1 / m_optimized * np.log10(x) - c_effective / m_optimized
    log_t_obs = refs[0][0] * np.log10(x_true) + refs[0][1]


    # u_obs_sim = np.ones_like(log_t_obs) * rng.uniform(0.4, 1.0, n_synth)
    # u_obs_sim = u_obs(
    #     tau_thresh=np.clip(np.random.normal(tau_obs, sigma_tau, n_synth), 0.0, None),
    #     # tau_thresh=0.0,
    #     # tau_thresh=0.4,
    #     p=p,
    #     T_a=t,
    #     RHi_a=rhi,
    #     G=None,
    #     beta=BETA,
    #     u_floor=0.0001,
    #     ei=EI_H2O,
    #     eta=ETA,
    #     q_ext=0.7,
    # )


    rhi = rhi + np.random.normal(0, sigma_rhi, n_synth)  # Error
    rhi = np.where((rhi > 0.0) & (rhi < 1.0), rhi, np.nan)
    # rhi = rng.uniform(0, 1.0, n_synth)  # completely unconstrained

    t_obs = 10**log_t_obs
    # t_obs = t_obs + np.random.normal(0, sigma_t_obs, n_synth)
    t_obs = t_obs - np.random.gamma(1.0, sigma_t_obs, size=n_synth)
    t_obs = t_obs * u_obs_sim
    t_obs = np.where((t_obs > t_min), t_obs, np.nan)
    log_t_obs = np.log10(t_obs)

    # t = t + np.random.normal(0, 3.0, n_synth) # Error

    # p = p + np.random.normal(0, 5000.0, n_synth)  # Error

    dt_subl_obs = H.dT_threshold(t, rhi, G=G_slope(p))
    x_obs = p / (
        p_i_0_murphy_koop(t)
        * (p_i_0_murphy_koop(t + dt_subl_obs) / p_i_0_murphy_koop(t) - rhi)
    )

    fig, ax = plt.subplots(figsize=(6 / 2.54, 5 / 2.54))
    plt.scatter(np.log10(x_obs), log_t_obs, s=1, c="k", linewidths=0)
    ax.set(
        xlabel="$\\log_{10} \\frac{{p}}{{e_\\text{{subl}} - e_\\text{{amb}}}}$",
        ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
        title="Synthetic data\n" + desc,
        xlim=(2, 7),
        ylim=(-1, 2.5),
    )
    for ref in refs:
        ax.plot(
            [2, 7],
            [ref[1] + ref[0] * 2, ref[1] + ref[0] * 7],
            ls="-",
            c="gray",
            lw=1.0,
        )

    r = linregress(
        log_t_obs[
            (~np.isnan(log_t_obs))
            & (~np.isnan(x_obs))
            & (10**log_t_obs > FIT_T_MIN)
            & (10**log_t_obs < FIT_T_MAX)
        ],
        np.log10(
            x_obs[
                (~np.isnan(log_t_obs))
                & (~np.isnan(x_obs))
                & (10**log_t_obs > FIT_T_MIN)
                & (10**log_t_obs < FIT_T_MAX)
            ]
        ),
    )
    plt.plot([2, 7], [(2 - r.intercept) / r.slope, (7 - r.intercept) / r.slope], "r-", lw=1)
    ax.text(
        0.95,
        0.05,
        f"$\\beta_\\text{{eff}}={r.slope:.3f}$",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        bbox=dict(facecolor="white", alpha=0.5, edgecolor="none"),
    )
    ax.axhspan(-1, np.log10(FIT_T_MIN), color="lightgray", alpha=0.5, lw=0.0)
    ax.axhspan(np.log10(FIT_T_MAX), 2.5, color="lightgray", alpha=0.5, lw=0.0)

    print("beta_eff=", r.slope)
    print(f"rvalue={r.rvalue:.3f}, pvalue={r.pvalue:.3e}, stderr={r.stderr:.3f}")

    # %%

    # %%
