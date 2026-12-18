# # %% TODO: fix legend, revise params s.t. no lifetimes gt 30s, or hash out.
# import seaborn as sns
# import matplotlib.pyplot as plt
# import numpy as np
# from transitrails.model import (
#     ModelledParameterSpace,
#     ContrailSimulation,
#     plotting as pl,
# )

# # %%
# mps = ModelledParameterSpace(
#     nvPM_EI=10 ** np.linspace(11, 16, 21),
#     vPM_EI=[0, 1e17],
#     ambient_n_init=[0],
#     # T_a=np.arange(200, 222, 2),
#     T_a=[200, 210, 220],
#     RHi_a=[0.6],
#     # beta=[1.1],
#     # beta=[0.9],
#     # tau_m=[0.01],
#     beta=[0.8],
#     tau_m=[0.002608053602],
#     # mixing_model=["hybrid"],
#     mixing_model=["single_stage"],
# )
# mps.simulate_all()

# # %%
# df = mps.get_dataframe(
#     properties=[
#         "t_obs",
#         "t_obs_start",
#         "t_obs_end",
#         "AEIi",
#         "tau_max",
#         "ri_subs",
#         "t_subs",
#         "T_act",
#         "T_subs",
#         "t_mixing_line_subsat",
#     ],
#     tau_thresh=0.4,
# )
# df["delta"] = np.log10(df.t_mixing_line_subsat) - np.log10(df.t_obs_end)
# df["dT_subl"] = [r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps.results]
# df["ri_subs"] *= 1e6
# df_w_vpm = df[df.vPM_EI != 0]
# df_res = df[df.vPM_EI == 0]
# fig, axes = plt.subplots(
#     5, 1, figsize=(6 / 2.54, 15 / 2.54), sharex=True, layout="compressed"
# )
# (
#     ax_aei,
#     ax_tau,
#     ax_ri,
#     # ax_tsubs,
#     # ax_tsubl,
#     ax_tobs,
#     ax_delta,
# ) = axes


# sns.lineplot(
#     data=df_res, y="AEIi", x="nvPM_EI", hue="T_a", ax=ax_aei, palette="flare_r", lw=1
# )
# sns.lineplot(
#     data=df_w_vpm,
#     y="AEIi",
#     x="nvPM_EI",
#     hue="T_a",
#     ax=ax_aei,
#     palette="flare_r",
#     lw=1,
#     alpha=1,
#     ls=":",
# )
# ax_aei.set_yscale("log")
# ax_aei.set_xscale("log")
# ax_aei.get_legend().remove()
# ax_aei.set_ylabel("AEI$_\\text{ice}$ (kg$^{-1}$)", fontsize="small")
# ax_aei.set_yticks(np.logspace(11, 16, 6))

# sns.lineplot(
#     data=df_res, y="tau_max", x="nvPM_EI", hue="T_a", ax=ax_tau, palette="flare_r", lw=1
# )
# sns.lineplot(
#     data=df_w_vpm,
#     y="tau_max",
#     x="nvPM_EI",
#     hue="T_a",
#     ax=ax_tau,
#     palette="flare_r",
#     lw=1,
#     alpha=1,
#     ls=":",
# )
# ax_tau.set_yscale("log")
# ax_tau.set_xscale("log")
# ax_tau.get_legend().remove()
# ax_tau.set_ylabel("Peak optical thickness", fontsize="small")
# ax_tau.axhline(0.7, color="k", ls="-", lw=0.5)
# ax_tau.legend(
#     handles=[
#         plt.Line2D(
#             [0], [0], color="k", ls="-", lw=0.5, label=r"$\tau_\mathrm{thresh} = 0.7$"
#         )
#     ],
#     loc="lower right",
#     fontsize="small",
# )

# sns.lineplot(
#     data=df_res, y="ri_subs", x="nvPM_EI", hue="T_a", ax=ax_ri, palette="flare_r", lw=1
# )
# sns.lineplot(
#     data=df_w_vpm,
#     y="ri_subs",
#     x="nvPM_EI",
#     hue="T_a",
#     ax=ax_ri,
#     palette="flare_r",
#     lw=1,
#     alpha=1,
#     ls=":",
# )
# # ax_ri.set_yscale('log')
# ax_ri.set_xscale("log")
# ax_ri.get_legend().remove()
# ax_ri.set_ylabel("Peak radius (µm)", fontsize="small")

# # sns.lineplot(data=df_res, y='t_subs', x='nvPM_EI', hue='T_a', ax=ax_tsubs, palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='t_subs', x='nvPM_EI', hue='T_a', ax=ax_tsubs, palette='flare_r', lw=1, alpha=1, ls=':')
# # ax_tsubs.set_yscale('log')
# # ax_tsubs.set_xscale('log')
# # ax_tsubs.get_legend().remove()
# # ax_tsubs.set_ylabel("Subsaturation point (s)", fontsize='small')

# sns.lineplot(
#     data=df_res, y="delta", x="nvPM_EI", hue="T_a", ax=ax_delta, palette="flare_r", lw=1
# )
# sns.lineplot(
#     data=df_w_vpm,
#     y="delta",
#     x="nvPM_EI",
#     hue="T_a",
#     ax=ax_delta,
#     palette="flare_r",
#     lw=1,
#     alpha=1,
#     ls=":",
# )
# ax_delta.set_xscale("log")
# ax_delta.get_legend().remove()
# ax_delta.set_ylabel(
#     r"$\delta = \log(t_{\text{subl}}) - \log(t_{\text{obs}})$", fontsize="small"
# )
# ax_delta.set_ylim(0, 3)

# # TODO: maybe remove this, it's just horizontal lines, constant for each temperature could maybe annotate on the t_subl plot.
# # sns.lineplot(data=df_res, y='t_mixing_line_subsat', x='nvPM_EI', hue='T_a', ax=ax_tsubl, palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='t_mixing_line_subsat', x='nvPM_EI', hue='T_a', ax=ax_tsubl, palette='flare_r', lw=1, alpha=1, ls=':')
# # # ax_tsubl.set_yscale('log')
# # ax_tsubl.set_xscale('log')
# # ax_tsubl.get_legend().remove()
# # ax_tsubl.set_ylabel("Complete sublimation point (s)", fontsize='small')
# # ax_tsubl.set_ylim(0, 45)

# sns.lineplot(
#     data=df_res, y="t_obs", x="nvPM_EI", hue="T_a", ax=ax_tobs, palette="flare_r", lw=1
# )
# sns.lineplot(
#     data=df_w_vpm,
#     y="t_obs",
#     x="nvPM_EI",
#     hue="T_a",
#     ax=ax_tobs,
#     palette="flare_r",
#     lw=1,
#     alpha=1,
#     ls=":",
# )
# ax_tobs.set_xscale("log")
# ax_tobs.get_legend().remove()
# ax_tobs.set_ylabel("Observable lifetime (s)", fontsize="small")
# ax_tobs.set_ylim(0, 45)
# ax_tobs.set_xlim(1e11, 1e16)
# temps = sorted(df_res.T_a.unique())
# T_show = min(temps)
# g = df_res[df_res.T_a == T_show]
# x_show = 7e15
# y_subl = g.t_mixing_line_subsat.iloc[0]
# y_obs = np.interp(x_show, g.nvPM_EI, g.t_obs)

# ax_tobs.hlines(y_subl, 1e11, 1e16, color="0.6", lw=0.6, ls="--", zorder=0)
# ax_tobs.annotate(
#     "",
#     xy=(x_show, y_subl),
#     xytext=(x_show, y_obs),
#     arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.4"),
# )
# ax_tobs.text(
#     x_show / 1.3,
#     (y_subl + y_obs) / 2,
#     r"$\delta$",
#     fontsize=7,
#     color="0.4",
#     va="center",
#     ha="right",
# )
# ax_tobs.text(
#     1.2e11,
#     y_subl - 1,
#     r"$t_\mathrm{subl}(T_\text{amb}=" + str(T_show) + r")$",
#     fontsize=6.5,
#     color="0.6",
#     va="top",
#     bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
# )
# # colors = dict(zip(temps, sns.color_palette('flare_r', len(temps))))

# # for T_a, g in df_res.groupby('T_a'):
# #     ax_tobs.axhline(g.t_mixing_line_subsat.iloc[0],
# #                     color=colors[T_a], lw=0.6, ls='--', zorder=0)


# for ax, char in zip(axes, "abcdefghi"):
#     ax.set_title("")
#     ax.text(
#         0.0,
#         1.02,
#         f"({char})",
#         transform=ax.transAxes,
#         fontsize="small",
#         va="bottom",
#         ha="left",
#     )

# axes[-1].tick_params(labelbottom=True)
# handles, labels = axes[-1].get_legend_handles_labels()
# axes[-1].legend(
#     handles[:6],
#     labels[:6],
#     ncol=3,
#     loc="upper center",
#     bbox_to_anchor=(0.5, -0.3),
#     fontsize="small",
#     title="Ambient Temperature (K)",
#     title_fontsize="small",
# )
# axes[-1].set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize="small")
# fig.savefig("paper/output/fig05.pdf")


# # %%
# mps_rh = ModelledParameterSpace(
#     nvPM_EI=10 ** np.linspace(11, 16, 21),
#     vPM_EI=[0, 1e17],
#     ambient_n_init=[0],
#     T_a=[216],
#     RHi_a=[0.2, 0.4, 0.6, 0.8],
#     beta=[1.1],
#     tau_m=[0.01],
#     mixing_model=["hybrid"],
# )
# mps_rh.simulate_all()

# # %%
# PROPS = [
#     "t_obs",
#     "t_obs_start",
#     "t_obs_end",
#     "AEIi",
#     "tau_max",
#     "ri_subs",
#     "t_subs",
#     "T_act",
#     "T_subs",
#     "t_mixing_line_subsat",
# ]

# df_rh = mps_rh.get_dataframe(properties=PROPS, tau_thresh=0.4)
# df_rh["delta"] = np.log10(df_rh.t_mixing_line_subsat) - np.log10(df_rh.t_obs_end)
# df_rh["dT_subl"] = [
#     r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps_rh.results
# ]
# df_rh.ri_subs *= 1e6
# df_w_vpm_rh = df_rh[df_rh.vPM_EI != 0]
# df_res_rh = df_rh[df_rh.vPM_EI == 0]

# fig, axes_rh = plt.subplots(
#     5, 1, figsize=(6 / 2.54, 15 / 2.54), sharex=True, layout="compressed"
# )
# ax_aei_rh, ax_tau_rh, ax_ri_rh, ax_tobs_rh, ax_delta_rh = axes_rh


# def _pair(y, ax, **kw):
#     sns.lineplot(
#         data=df_res_rh,
#         y=y,
#         x="nvPM_EI",
#         hue="RHi_a",
#         ax=ax,
#         palette="crest",
#         lw=1,
#         **kw,
#     )
#     sns.lineplot(
#         data=df_w_vpm_rh,
#         y=y,
#         x="nvPM_EI",
#         hue="RHi_a",
#         ax=ax,
#         palette="crest",
#         lw=1,
#         ls=":",
#         **kw,
#     )
#     ax.set_xscale("log")
#     ax.get_legend().remove()


# _pair("AEIi", ax_aei_rh)
# ax_aei_rh.set(yscale="log", ylabel="AEI$_\\text{ice}$ (kg$^{-1}$)")
# ax_aei_rh.set_yticks(np.logspace(11, 16, 6))

# _pair("tau_max", ax_tau_rh)
# ax_tau_rh.set(yscale="log", ylabel="Peak optical thickness")
# ax_tau_rh.axhline(0.7, color="k", ls="-", lw=0.5)
# ax_tau_rh.legend(
#     handles=[
#         plt.Line2D(
#             [0], [0], color="k", ls="-", lw=0.5, label=r"$\tau_\mathrm{thresh} = 0.7$"
#         )
#     ],
#     loc="lower right",
#     fontsize="small",
# )

# _pair("ri_subs", ax_ri_rh)
# ax_ri_rh.set(ylabel="Peak radius (µm)")

# _pair("t_obs", ax_tobs_rh)
# ax_tobs_rh.set(ylabel="Observable lifetime (s)", ylim=(0, 45), xlim=(1e11, 1e16))

# RHi_show = max(df_res_rh.RHi_a.unique())
# g = df_res_rh[df_res_rh.RHi_a == RHi_show]
# x_show = 7e15
# y_subl = g.t_mixing_line_subsat.iloc[0]
# y_obs = np.interp(x_show, g.nvPM_EI, g.t_obs)
# ax_tobs_rh.hlines(y_subl, 1e11, 1e16, color="0.6", lw=0.6, ls="--", zorder=0)
# ax_tobs_rh.annotate(
#     "",
#     xy=(x_show, y_subl),
#     xytext=(x_show, y_obs),
#     arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.4"),
# )
# ax_tobs_rh.text(
#     x_show / 1.3,
#     (y_subl + y_obs) / 2,
#     r"$\delta$",
#     fontsize=7,
#     color="0.4",
#     va="center",
#     ha="right",
# )
# ax_tobs_rh.text(
#     1.2e11,
#     y_subl - 1,
#     r"$t_\mathrm{subl}(\mathrm{RHi}=" + f"{RHi_show:g}" + r")$",
#     fontsize=6.5,
#     color="0.6",
#     va="top",
#     bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
# )

# _pair("delta", ax_delta_rh)
# ax_delta_rh.set(
#     ylabel=r"$\delta = \log(t_{\text{subl}}) - \log(t_{\text{obs}})$", ylim=(0, 3)
# )

# for ax, char in zip(axes_rh, "abcdefghi"):
#     ax.set_title("")
#     ax.text(
#         0.0,
#         1.02,
#         f"({char})",
#         transform=ax.transAxes,
#         fontsize="small",
#         va="bottom",
#         ha="left",
#     )

# axes_rh[-1].tick_params(labelbottom=True)
# h, l = axes_rh[-1].get_legend_handles_labels()
# axes_rh[-1].legend(
#     h[:4],
#     l[:4],
#     ncol=4,
#     loc="upper center",
#     bbox_to_anchor=(0.5, -0.3),
#     fontsize="small",
#     title="Ambient RHi",
#     title_fontsize="small",
# )
# axes_rh[-1].set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize="small")

# fig.savefig("paper/output/fig05_rhi2.pdf")

# # %%

# fig, axs = plt.subplots(
#     5, 2, figsize=(12 / 2.54, 16 / 2.54), sharex=True, sharey="row", layout="compressed"
# )

# COLS = [
#     dict(
#         res=df_res[df_res.T_a >= 210],
#         vpm=df_w_vpm[df_w_vpm.T_a >= 210],
#         hue="T_a",
#         pal="flare_r",
#         lbl="Ambient temperature (K)",
#         ncol=3,
#     ),
#     dict(
#         res=df_res_rh,
#         vpm=df_w_vpm_rh,
#         hue="RHi_a",
#         pal="crest",
#         lbl="Ambient RHi",
#         ncol=4,
#     ),
# ]

# ROWS = [
#     ("AEIi", "AEI$_\\text{ice}$ (kg$^{-1}$)", "log"),
#     ("tau_max", "Peak optical thickness", "linear"),
#     ("ri_subs", "Peak radius (µm)", "linear"),
#     ("t_obs", "Observable lifetime (s)", "linear"),
#     ("delta", r"$\delta = \log(t_{\text{subl}}) - \log(t_{\text{obs}})$", "linear"),
# ]

# for j, c in enumerate(COLS):
#     for i, (y, ylab, yscale) in enumerate(ROWS):
#         ax = axs[i, j]
#         sns.lineplot(
#             data=c["res"], y=y, x="nvPM_EI", hue=c["hue"], ax=ax, palette=c["pal"], lw=1
#         )
#         sns.lineplot(
#             data=c["vpm"],
#             y=y,
#             x="nvPM_EI",
#             hue=c["hue"],
#             ax=ax,
#             palette=c["pal"],
#             lw=1,
#             ls=":",
#         )
#         ax.set(xscale="log", yscale=yscale)
#         ax.get_legend().remove()
#         ax.set_ylabel(ylab if j == 0 else "", fontsize="small")

#     # --- delta annotation on the observable-lifetime panel ---
#     ax = axs[3, j]
#     if c["hue"] == "T_a":
#         key = c["res"][c["hue"]].min()
#     else:
#         key = c["res"][c["hue"]].max()
#     g = c["res"][c["res"][c["hue"]] == key]
#     x_show, y_subl = 7e15, g.t_mixing_line_subsat.iloc[0]
#     y_obs = np.interp(x_show, g.nvPM_EI, g.t_obs)
#     ax.hlines(y_subl, 1e11, 1e16, color="0.6", lw=0.6, ls="--", zorder=0)
#     ax.annotate(
#         "",
#         xy=(x_show, y_subl),
#         xytext=(x_show, y_obs),
#         arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.4"),
#     )
#     ax.text(
#         x_show / 1.3,
#         (y_subl + y_obs) / 2,
#         r"$\delta$",
#         fontsize=7,
#         color="0.4",
#         va="center",
#         ha="right",
#     )
#     if c["hue"] == "T_a":
#         ax.text(
#             1.2e11,
#             y_subl - 1,
#             r"$t_\mathrm{subl}(T_\text{amb}=" + str(key) + r"~\mathrm{K})$",
#             fontsize=6.5,
#             color="0.6",
#             va="top",
#             bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
#         )
#     else:
#         ax.text(
#             1.2e11,
#             y_subl - 1,
#             r"$t_\mathrm{subl}(\text{RHi}_\text{amb}=" + str(key) + r")$",
#             fontsize=6.5,
#             color="0.6",
#             va="top",
#             bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
#         )

#     # --- threshold marker on the optical-thickness panel ---
#     axs[1, j].axhline(0.7, color="k", ls="-", lw=0.5)

#     # --- per-column legend below the bottom panel ---
#     ax = axs[-1, j]
#     ax.tick_params(labelbottom=True)
#     ax.set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize="small")
#     h, l = ax.get_legend_handles_labels()
#     n = c["res"][c["hue"]].nunique()
#     ax.legend(
#         h[:n],
#         l[:n],
#         ncol=c["ncol"],
#         loc="upper center",
#         bbox_to_anchor=(0.5, -0.32),
#         fontsize="x-small",
#         title=c["lbl"],
#         title_fontsize="small",
#     )

# axs[1, 0].legend(
#     handles=[
#         plt.Line2D(
#             [0], [0], color="k", ls="-", lw=0.5, label=r"$\tau_\mathrm{thresh} = 0.7$"
#         )
#     ],
#     loc="upper left",
#     fontsize="small",
# )

# axs[0, 0].set_yticks(np.logspace(11, 16, 6))
# axs[0, 0].set_ylim(3e10, 1e16)
# axs[3, 0].set(ylim=(0, 60), xlim=(1e11, 1e16), yscale="linear")
# axs[4, 0].set_ylim(0, 1.5)

# char = iter("abcdefghij")
# for i in range(5):
#     for j in range(2):
#         axs[i, j].set_title("")
#         axs[i, j].text(
#             0.0,
#             1.02,
#             f"({next(char)})",
#             transform=axs[i, j].transAxes,
#             fontsize="small",
#             va="bottom",
#             ha="left",
#         )

# fig.savefig("paper/output/fig05_combined2.pdf")


# # mps_rh = ModelledParameterSpace(nvPM_EI=10**np.linspace(11, 16, 11), vPM_EI=[0, 1e17], ambient_n_init=[0], T_a=[216], RHi_a=[.2,.4,.6,.8])
# # mps_rh.simulate_all()
# # # %%

# # df_rh = mps_rh.get_dataframe(properties=['t_obs', 't_obs_start', 't_obs_end', 'AEIi', 'tau_max', 'ri_subs', 't_subs', 'T_act', 'T_subs', 't_mixing_line_subsat'])
# # df_rh.ri_subs *= 1e6
# # df_w_vpm_rh = df_rh[df_rh.vPM_EI!=0]
# # df_res_rh = df_rh[df_rh.vPM_EI==0]
# # fig, axes = plt.subplots(5,1, figsize=(6/2.54,15/2.54), sharex=True, layout='compressed')
# # sns.lineplot(data=df_res_rh, y='AEIi', x='nvPM_EI', hue='RHi_a', ax=axes[0], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='AEIi', x='nvPM_EI', hue='RHi_a', ax=axes[0], palette='crest', lw=1, alpha=1, ls=':')
# # axes[0].set_yscale('log')
# # axes[0].set_xscale('log')
# # axes[0].get_legend().remove()
# # axes[0].set_ylabel("AEI$_\\text{ice}$ (kg$^{-1}$)", fontsize='small')
# # axes[0].set_title("(a)", loc='left', fontsize='small')
# # axes[0].set_yticks(np.logspace(11, 16, 6))

# # sns.lineplot(data=df_res_rh, y='tau_max', x='nvPM_EI', hue='RHi_a', ax=axes[1], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='tau_max', x='nvPM_EI', hue='RHi_a', ax=axes[1], palette='crest', lw=1, alpha=1, ls=':')
# # axes[1].set_yscale('log')
# # axes[1].set_xscale('log')
# # axes[1].get_legend().remove()
# # axes[1].set_ylabel("Peak optical thickness", fontsize='small')
# # axes[1].set_title("(b)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='ri_subs', x='nvPM_EI', hue='RHi_a', ax=axes[2], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='ri_subs', x='nvPM_EI', hue='RHi_a', ax=axes[2], palette='crest', lw=1, alpha=1, ls=':')
# # axes[2].set_yscale('log')
# # axes[2].set_xscale('log')
# # axes[2].get_legend().remove()
# # axes[2].set_ylabel("Peak radius (µm)", fontsize='small')
# # axes[2].set_title("(c)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='t_subs', x='nvPM_EI', hue='RHi_a', ax=axes[3], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_subs', x='nvPM_EI', hue='RHi_a', ax=axes[3], palette='crest', lw=1, alpha=1, ls=':')
# # axes[3].set_yscale('log')
# # axes[3].set_xscale('log')
# # axes[3].get_legend().remove()
# # axes[3].set_ylabel("Subsaturation point (s)", fontsize='small')
# # axes[3].set_title("(d)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='t_mixing_line_subsat', x='nvPM_EI', hue='RHi_a', ax=axes[4], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_mixing_line_subsat', x='nvPM_EI', hue='RHi_a', ax=axes[4], palette='crest', lw=1, alpha=1, ls=':')
# # # axes[4].set_yscale('log')
# # axes[4].set_xscale('log')
# # axes[4].get_legend().remove()
# # axes[4].set_ylabel("Complete sublimation point (s)", fontsize='small')
# # axes[4].set_title("(e)", loc='left', fontsize='small')
# # axes[4].set_ylim(0, 45)

# # sns.lineplot(data=df_res_rh, y='t_obs', x='nvPM_EI', hue='RHi_a', ax=axes[5], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_obs', x='nvPM_EI', hue='RHi_a', ax=axes[5], palette='crest', lw=1, alpha=1, ls=':')
# # axes[5].set_xscale('log')
# # axes[5].get_legend().remove()
# # axes[5].set_ylabel("Observable lifetime (s)", fontsize='small')
# # axes[5].set_title("(f)", loc='left', fontsize='small')
# # axes[5].set_ylim(0, 45)
# # axes[5].set_xlim(1e11, 1e16)


# # axes[5].tick_params(labelbottom=True)
# # handles, labels = axes[5].get_legend_handles_labels()
# # axes[5].legend(handles[:4], labels[:4], ncol=3, loc="upper center", bbox_to_anchor=(.4,-.3), fontsize='x-small', title="RHi", title_fontsize='small')
# # axes[5].set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize='small')

# # fig.savefig('paper/output/fig05_rhi.pdf')


# # # %%
# # fig, axs = plt.subplots(6, 2, figsize=(10/2.54,16/2.54), sharex=True, sharey='row', layout='compressed')

# # axes = axs[:,0]
# # axes_rh = axs[:,1]


# # sns.lineplot(data=df_res, y='AEIi', x='nvPM_EI', hue='T_a', ax=axes[0], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='AEIi', x='nvPM_EI', hue='T_a', ax=axes[0], palette='flare_r', lw=1, alpha=1, ls=':')
# # axes[0].set_yscale('log')
# # axes[0].set_xscale('log')
# # axes[0].get_legend().remove()
# # axes[0].set_ylabel("AEI$_\\text{ice}$ (kg$^{-1}$)", fontsize='small')
# # axes[0].set_title("(a)", loc='left', fontsize='small')
# # axes[0].set_yticks(np.logspace(11, 16, 6))

# # sns.lineplot(data=df_res, y='tau_max', x='nvPM_EI', hue='T_a', ax=axes[1], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='tau_max', x='nvPM_EI', hue='T_a', ax=axes[1], palette='flare_r', lw=1, alpha=1, ls=':')
# # # axes[1].set_yscale('log')
# # axes[1].set_xscale('log')
# # axes[1].get_legend().remove()
# # axes[1].set_ylabel("Peak optical thickness", fontsize='small')
# # axes[1].set_title("(c)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res, y='ri_subs', x='nvPM_EI', hue='T_a', ax=axes[2], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='ri_subs', x='nvPM_EI', hue='T_a', ax=axes[2], palette='flare_r', lw=1, alpha=1, ls=':')
# # # axes[2].set_yscale('log')
# # axes[2].set_xscale('log')
# # axes[2].get_legend().remove()
# # axes[2].set_ylabel("Peak radius (µm)", fontsize='small')
# # axes[2].set_title("(e)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res, y='t_subs', x='nvPM_EI', hue='T_a', ax=axes[3], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='t_subs', x='nvPM_EI', hue='T_a', ax=axes[3], palette='flare_r', lw=1, alpha=1, ls=':')
# # # axes[3].set_yscale('log')
# # axes[3].set_xscale('log')
# # axes[3].get_legend().remove()
# # axes[3].set_ylabel("Subsaturation point (s)", fontsize='small')
# # axes[3].set_title("(g)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res, y='t_mixing_line_subsat', x='nvPM_EI', hue='T_a', ax=axes[4], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='t_mixing_line_subsat', x='nvPM_EI', hue='T_a', ax=axes[4], palette='flare_r', lw=1, alpha=1, ls=':')
# # # axes[4].set_yscale('log')
# # axes[4].set_xscale('log')
# # axes[4].get_legend().remove()
# # axes[4].set_ylabel("Complete sublimation point (s)", fontsize='small')
# # axes[4].set_title("(i)", loc='left', fontsize='small')
# # axes[4].set_ylim(0, 45)

# # sns.lineplot(data=df_res, y='t_obs', x='nvPM_EI', hue='T_a', ax=axes[5], palette='flare_r', lw=1)
# # sns.lineplot(data=df_w_vpm, y='t_obs', x='nvPM_EI', hue='T_a', ax=axes[5], palette='flare_r', lw=1, alpha=1, ls=':')
# # axes[5].set_xscale('log')
# # axes[5].get_legend().remove()
# # axes[5].set_ylabel("Observable lifetime (s)", fontsize='small')
# # axes[5].set_title("(k)", loc='left', fontsize='small')
# # axes[5].set_ylim(0, 45)
# # axes[5].set_xlim(1e11, 1e16)


# # axes[5].tick_params(labelbottom=True)
# # handles, labels = axes[5].get_legend_handles_labels()
# # axes[5].legend(handles[:6], labels[:6], ncol=3, loc="upper right", bbox_to_anchor=(1.0,-.35), fontsize='x-small', title="Ambient Temperature (K)", title_fontsize='small')
# # axes[5].set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize='small')


# # sns.lineplot(data=df_res_rh, y='AEIi', x='nvPM_EI', hue='RHi_a', ax=axes_rh[0], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='AEIi', x='nvPM_EI', hue='RHi_a', ax=axes_rh[0], palette='crest', lw=1, alpha=1, ls=':')
# # axes_rh[0].set_yscale('log')
# # axes_rh[0].set_xscale('log')
# # axes_rh[0].get_legend().remove()
# # axes_rh[0].set_ylabel("AEI$_\\text{ice}$ (kg$^{-1}$)", fontsize='small')
# # axes_rh[0].set_title("(b)", loc='left', fontsize='small')
# # axes_rh[0].set_yticks(np.logspace(11, 16, 6))

# # sns.lineplot(data=df_res_rh, y='tau_max', x='nvPM_EI', hue='RHi_a', ax=axes_rh[1], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='tau_max', x='nvPM_EI', hue='RHi_a', ax=axes_rh[1], palette='crest', lw=1, alpha=1, ls=':')
# # # axes_rh[1].set_yscale('log')
# # axes_rh[1].set_xscale('log')
# # axes_rh[1].get_legend().remove()
# # axes_rh[1].set_ylabel("Peak optical thickness", fontsize='small')
# # axes_rh[1].set_title("(d)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='ri_subs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[2], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='ri_subs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[2], palette='crest', lw=1, alpha=1, ls=':')
# # # axes_rh[2].set_yscale('log')
# # axes_rh[2].set_xscale('log')
# # axes_rh[2].get_legend().remove()
# # axes_rh[2].set_ylabel("Peak radius (µm)", fontsize='small')
# # axes_rh[2].set_title("(f)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='t_subs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[3], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_subs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[3], palette='crest', lw=1, alpha=1, ls=':')
# # # axes_rh[3].set_yscale('log')
# # axes_rh[3].set_xscale('log')
# # axes_rh[3].get_legend().remove()
# # axes_rh[3].set_ylabel("Subsaturation point (s)", fontsize='small')
# # axes_rh[3].set_title("(h)", loc='left', fontsize='small')

# # sns.lineplot(data=df_res_rh, y='t_mixing_line_subsat', x='nvPM_EI', hue='RHi_a', ax=axes_rh[4], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_mixing_line_subsat', x='nvPM_EI', hue='RHi_a', ax=axes_rh[4], palette='crest', lw=1, alpha=1, ls=':')
# # # axes_rh[4].set_yscale('log')
# # axes_rh[4].set_xscale('log')
# # axes_rh[4].get_legend().remove()
# # axes_rh[4].set_ylabel("Complete sublimation point (s)", fontsize='small')
# # axes_rh[4].set_title("(j)", loc='left', fontsize='small')
# # axes_rh[4].set_ylim(0, 45)

# # sns.lineplot(data=df_res_rh, y='t_obs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[5], palette='crest', lw=1)
# # sns.lineplot(data=df_w_vpm_rh, y='t_obs', x='nvPM_EI', hue='RHi_a', ax=axes_rh[5], palette='crest', lw=1, alpha=1, ls=':')
# # axes_rh[5].set_xscale('log')
# # axes_rh[5].get_legend().remove()
# # axes_rh[5].set_ylabel("Observable lifetime (s)", fontsize='small')
# # axes_rh[5].set_title("(l)", loc='left', fontsize='small')
# # axes_rh[5].set_ylim(0, 45)
# # axes_rh[5].set_xlim(1e11, 1e16)


# # axes_rh[5].tick_params(labelbottom=True)
# # handles, labels = axes_rh[5].get_legend_handles_labels()
# # axes_rh[5].legend(handles[:4], labels[:4], ncol=2, loc="upper right", bbox_to_anchor=(1.0, -0.35), fontsize='x-small', title="RHi", title_fontsize='small')
# # axes_rh[5].set_xlabel("Non-volatile particulate EI (kg$^{-1}$)", fontsize='small')


# # axes[0].set_ylim(3e10, 1e16)
# # axes[1].set_ylim(0, 8.3)
# # axes[2].set_ylim(0, 7)
# # axes[3].set_ylim(0, 45)
# # axes[4].set_ylim(0, 45)
# # axes[5].set_ylim(0, 45)

# # fig.savefig('paper/output/fig05_combined.pdf')


# # %%
# sim_hot = ContrailSimulation(vPM_EI=0, ambient_n_init=0, T_a=221, RHi_a=0.6)
# res_hot = sim_hot.run()
# sim_cold = ContrailSimulation(vPM_EI=0, ambient_n_init=0, T_a=211, RHi_a=0.6)
# res_cold = sim_cold.run()
# fig, ax = plt.subplots()

# pl.plot_growth_rate(res_cold, ax=ax, alpha=1)
# pl.plot_growth_rate(res_hot, ax=ax)

# # plt.xscale('linear')
# # %%

# fig, (ax_h, ax) = plt.subplots(
#     1,
#     2,
#     figsize=(8 / 2.54, 6 / 2.54),
#     layout="constrained",
#     width_ratios=[0.2, 1],
#     sharey=True,
# )

# for d, m, lab in [
#     (df_res, "o", r"$T_\mathrm{amb}$ sweep"),
#     (df_res_rh, "^", r"$\mathrm{RHi}_\mathrm{amb}$ sweep"),
# ]:
#     ok = d.tau_max > 5
#     ax.scatter(
#         np.log10(d.dT_subl[~ok]),
#         d.delta[~ok],
#         marker=m,
#         s=3,
#         facecolor="none",
#         edgecolor="0.75",
#         lw=0.5,
#     )
#     s = ax.scatter(
#         np.log10(d.dT_subl[ok]),
#         d.delta[ok],
#         marker=m,
#         s=5,
#         c=np.log10(d.nvPM_EI[ok]),
#         cmap="viridis",
#         lw=0,
#     )

# p = np.polyfit(
#     np.log10(df_res[df_res.tau_max > 5].dT_subl), df_res[df_res.tau_max > 5].delta, 1
# )
# gx = np.linspace(np.log10(df_res.dT_subl.min()), np.log10(df_res.dT_subl.max()), 50)
# ax.plot(gx, np.polyval(p, gx), "k-", lw=1, label=rf"slope = {p[0]:.2f}")
# ax.set(
#     xlabel=r"$\log_{10} \Delta T_\mathrm{subl}$",
# )
# ax_h.set(ylabel=r"$\delta$")
# ax.legend(fontsize="small")
# plt.colorbar(s, label=r"$\log_{10}$ nvPM EI (kg$^{-1}$)")
# ax_h.hist(df.delta, orientation="horizontal", bins=np.linspace(0, 4.0, 41))
# ax_h.set_xscale("log")
# # %%
# from matplotlib.colors import LogNorm
# from scipy.stats import linregress

# import pandas as pd

# dfs = []
# for tau_thresh in np.arange(0.0, 1.0, 0.1):
#     df1 = mps.get_dataframe(
#         properties=[
#             "t_obs",
#             "t_obs_start",
#             "t_obs_end",
#             "AEIi",
#             "tau_max",
#             "ri_subs",
#             "t_subs",
#             "T_act",
#             "T_subs",
#             "t_mixing_line_subsat",
#         ],
#         tau_thresh=tau_thresh,
#     )
#     df1["dT_subl"] = [
#         r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps.results
#     ]
#     df1["tau_thresh"] = tau_thresh
#     dfs.append(df1)

#     df1 = mps_rh.get_dataframe(
#         properties=[
#             "t_obs",
#             "t_obs_start",
#             "t_obs_end",
#             "AEIi",
#             "tau_max",
#             "ri_subs",
#             "t_subs",
#             "T_act",
#             "T_subs",
#             "t_mixing_line_subsat",
#         ],
#         tau_thresh=tau_thresh,
#     )
#     df1["dT_subl"] = [
#         r.T[r.mixing.T_subsat_index] - r.mixing.T_a for _, r in mps_rh.results
#     ]
#     df1["tau_thresh"] = tau_thresh
#     dfs.append(df1)

# df_all = pd.concat(dfs)
# df_all = df_all[df_all.vPM_EI != 0]
# df_all.ri_subs *= 1e6
# df_all["log_dT_subl"] = np.log10(df_all.dT_subl)
# df_all["delta"] = np.log10(df_all.t_mixing_line_subsat) - np.log10(df_all.t_obs)

# # df_all = pd.concat([df_w_vpm, df_w_vpm_rh])

# df_all["dT_sac"] = 223.0 - df_all.T_a
# df_all["log_dT_sac"] = np.log10(df_all.dT_sac)

# df_test = df_all[df_all.delta.notnull() & (df_all.AEIi > 1e15)]
# r = linregress(df_test.tau_max, df_test.delta)
# plt.scatter(
#     # np.log10(df_test.dT_sac),
#     df_all.tau_max,
#     df_all.delta,
#     # c=df_test.tau_max
#     c=df_all.AEIi,
#     norm=LogNorm(vmin=1e12, vmax=1e16),
# )
# plt.text(
#     0.95,
#     0.95,
#     f"Pearson r = {r.rvalue:.2f}\nP-value = ${r.pvalue:.2e}$\n$\delta = {r.intercept:.2f} {'+' if r.slope >= 0 else '-'} {abs(r.slope):.2f} \log_{{10}}(\tau_\mathrm{{max}}$)",
#     transform=plt.gca().transAxes,
#     fontsize=6,
#     va="top",
#     ha="right",
#     bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
# )
# tau_max_plot = np.linspace((df_test.tau_max.min()), (df_test.tau_max.max()), 100)
# plt.plot(
#     tau_max_plot,
#     r.intercept + r.slope * tau_max_plot,
#     "k-",
#     lw=1,
#     label=f"slope = {r.slope:.2f}",
# )
# plt.colorbar()


# from matplotlib.colors import LogNorm
# from scipy.stats import linregress

# fig, ax = plt.subplots(figsize=(6 / 2.54, 8 / 2.54), layout="constrained")
# df_all["dT_sac"] = 223.0 - df_all.T_a
# df_all["log_dT_sac"] = np.log10(df_all.dT_sac)

# df_test = df_all[df_all.delta.notnull() & (df_all.AEIi > 1e15)]
# r = linregress(np.log10(df_test.dT_subl), df_test.delta)
# # r = linregress(np.log10(df_test.dT_sac), df_test.delta)
# jitter_log_dt_subl = np.random.uniform(-0.01, 0.01, size=len(df_all))
# ax.scatter(
#     np.log10(df_all.dT_subl) + jitter_log_dt_subl,
#     # np.log10(df_all.dT_sac) + jitter_log_dt_subl,
#     df_all.delta,
#     # c=df_all.tau_max
#     c=df_all.AEIi,
#     norm=LogNorm(vmin=1e12, vmax=1e16),
#     linewidths=0,
#     s=5,
# )
# log_dT_plot = np.linspace(
#     (np.log10(df_test.dT_subl).min()), (np.log10(df_test.dT_subl).max()), 100
# )
# # log_dT_plot = np.linspace((np.log10(df_test.dT_sac).min()), (np.log10(df_test.dT_sac).max()), 100)
# ax.plot(
#     log_dT_plot,
#     r.intercept + r.slope * log_dT_plot,
#     "k-",
#     lw=1,
#     label=f"slope = {r.slope:.2f}",
# )
# ax.text(
#     0.95,
#     0.95,
#     f"Pearson r = {r.rvalue:.2f}\nP-value = ${r.pvalue:.2e}$\n$\delta = {r.intercept:.2f} {'+' if r.slope >= 0 else '-'} {abs(r.slope):.2f} \log_{{10}}(\Delta T_\mathrm{{subl}}$)",
#     transform=ax.transAxes,
#     fontsize=6,
#     va="top",
#     ha="right",
#     bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
# )
# plt.colorbar(ax.collections[0], label=r"AEI$_\mathrm{ice}$ (kg$^{-1}$)")
# ax.set(xlabel=r"$\log_{10} \Delta T_\mathrm{subl}$ (K)", ylabel=r"$\delta$")
# # %%
# jitter_log_dt_subl = np.random.uniform(-0.02, 0.02, size=len(df_test))
# jitter_tau_thresh = np.random.uniform(-0.02, 0.02, size=len(df_test))
# plt.scatter(
#     df_test.log_dT_subl + jitter_log_dt_subl,
#     df_test.tau_thresh + jitter_tau_thresh,
#     c=df_test.delta,
#     linewidths=0,
#     s=5,
#     vmin=-0.05,
#     vmax=0.8,
# )
# plt.colorbar(label=r"$\delta$")
# plt.gca().set(
#     xlabel=r"$\log_{10} \Delta T_\mathrm{subl}$ (K)", ylabel=r"$\tau_\mathrm{thresh}$"
# )

# for tau_thresh in np.arange(0.0, 1.0, 0.1):
#     # work out ddelta / d log10(dT_subl) for each tau_thresh
#     df_tau = df_test[df_test.tau_thresh == tau_thresh]
#     df_tau = df_tau[df_tau.delta.notnull() & (df_tau.AEIi > 1e15)]
#     r = linregress(np.log10(df_tau.dT_subl), df_tau.delta)
#     plt.text(
#         0.05,
#         tau_thresh,
#         f"${{1}}/{{\\beta^\\prime}} = {r.slope:.2f}$",
#         # transform=plt.gca().transAxes,
#         fontsize=6,
#         va="center",
#         ha="left",
#         bbox=dict(facecolor="white", edgecolor="none", alpha=0.5, pad=0.5),
#     )

# # %%

# r_max = linregress(
#     np.log10(df_test[df_test.tau_thresh == df_test.tau_thresh.max()].dT_subl),
#     np.log10(df_test[df_test.tau_thresh == df_test.tau_thresh.max()].t_obs),
# )
# r_min = linregress(
#     np.log10(df_test[df_test.tau_thresh == 0.0].dT_subl),
#     np.log10(df_test[df_test.tau_thresh == 0.0].t_obs),
# )

# fig, ax = plt.subplots(figsize=(7 / 2.54, 5 / 2.54))
# plt.scatter(
#     np.log10(df_test.dT_subl),
#     np.log10(df_test.t_obs),
#     c=df_test.tau_thresh,
#     s=2,
#     linewidths=0,
# )
# plt.plot(
#     np.log10(df_test.dT_subl),
#     r_min.intercept + r_min.slope * np.log10(df_test.dT_subl),
#     "k--",
#     lw=1,
#     label=f"$\\beta_\\text{{eff}} = {-1/r_min.slope:.2f}$",
# )
# plt.plot(
#     np.log10(df_test.dT_subl),
#     r_max.intercept + r_max.slope * np.log10(df_test.dT_subl),
#     "k-",
#     lw=1,
#     label=f"$\\beta_\\text{{eff}} = {-1/r_max.slope:.2f}$",
# )
# plt.colorbar(label="Tau threshold")
# plt.xlabel("log(dT subl)")
# plt.ylabel("log(t_obs)")
# plt.legend()
# ax.set(
#     xlabel="$\\log_{10} \\Delta T_\\mathrm{{subl}}$ (K)",
#     ylabel="$\\log_{10} t_\\mathrm{{obs}}$ (s)",
#     title="Model vs. parameter space",
#     xlim=(-3, 1),
#     ylim=(-0.2, 2.5),
# )

# # %%

# # %%
# %% Sensitivity of transient contrails to T, RHi and p (Fig. 5)
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from transitrails.model import ModelledParameterSpace
from paper.tsubl_heatmap import sublimation_time  # analytical t_subl (heat map script)
from paper.baseline import BASELINE  # traffic-median ambient state

# --- Shared configuration -----------------------------------------------------
N_0 = 60
BETA = 0.8
# Single-stage profile equivalent to Schumann et al. (1998): N = 1 at tau_m
TAU_M = (N_0 / 7000.0) ** (1 / BETA)

NVPM_EI = 10 ** np.linspace(11, 16, 21)
VPM_EI = [0, 1e17]
PROPS = ["t_obs_end", "AEIi", "tau_max", "ri_subs", "t_mixing_line_subsat"]

SWEEPS = {
    "T_a": dict(
        values=[205.0, 209.0, 213.0, 217.0, 221.0],
        palette="flare_r",
        title="Ambient temperature (K)",
        fmt=lambda v: f"{v:g}",
    ),
    "RHi_a": dict(
        values=[0.1, 0.3, 0.5, 0.7, 0.9],
        palette="crest",
        title="Ambient RHi (\\%)",
        fmt=lambda v: f"{100 * v:g}",
    ),
    "pressure": dict(
        values=[200e2, 225e2, 250e2],
        palette="ch:s=-.2,r=.6",
        title="Ambient pressure (hPa)",
        fmt=lambda v: f"{v / 100:g}",
    ),
}

ROWS = [
    ("AEIi", r"AEI$_\mathrm{ice}$ (kg$^{-1}$)", "log"),
    ("tau_max", "Peak optical thickness", "log"),
    ("ri_subs", "Peak radius (µm)", "linear"),
    ("t_obs_end", "Lifetime (s)", "log"),
]

JET_PHASE_LIMIT_S = 30.0
CACHE_DIR = pathlib.Path("paper/cache")


# --- Simulation ---------------------------------------------------------------
def _cache_matches(df, name, values):
    """True if a cached sweep was run with these swept values and baseline."""
    if not np.allclose(np.sort(df[name].unique()), np.sort(values)):
        return False
    return all(
        np.allclose(df[k].unique(), v) for k, v in BASELINE.items() if k != name
    )


def run_sweep(name, values, use_cache=True):
    """Vary one ambient parameter around the baseline; cache the dataframe.

    A cached sweep is reused only if its swept values and baseline match.
    """
    cache = CACHE_DIR / f"sensitivity_{name}.pkl"
    if use_cache and cache.exists():
        df = pd.read_pickle(cache)
        if _cache_matches(df, name, values):
            return df

    ambient = {k: [v] for k, v in BASELINE.items()}
    ambient[name] = list(values)
    mps = ModelledParameterSpace(
        nvPM_EI=NVPM_EI,
        vPM_EI=VPM_EI,
        ambient_n_init=[600],
        beta=[BETA],
        tau_m=[TAU_M],
        N_0=[N_0],
        mixing_model=["single_stage"],
        **ambient,
    )
    mps.simulate_all()

    # tau_thresh = 0: lifetime is the full time the contrail exists
    df = mps.get_dataframe(properties=PROPS, tau_thresh=0.0)
    df["ri_subs"] *= 1e6
    df["t_subl_analytic"] = sublimation_time(
        df.T_a.to_numpy(float), df.RHi_a.to_numpy(float), df.pressure.to_numpy(float)
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


data = {name: run_sweep(name, cfg["values"]) for name, cfg in SWEEPS.items()}

# %% Figure
def sweep_colours(palette, n):
    """n colours from the palette, dropping its palest end so that every line
    stays visible on white."""
    cols = sns.color_palette(palette, n + 1)
    lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in cols]
    return cols[:-1] if lum[-1] > lum[0] else cols[1:]


# Analytical t_subl is marked by ticks just outside the right edge of each
# lifetime panel: as lines they sat under the volatile-activation curves,
# which run at almost exactly t_subl.
T_SUBL_MARK = dict(marker="<", ms=3.5, mew=0, ls="", clip_on=False)
T_SUBL_X = 1.04  # axes fraction


fig, axs = plt.subplots(
    len(ROWS),
    len(SWEEPS),
    figsize=(12 / 2.54, 10 / 2.54),
    sharex=True,
    sharey="row",
    layout="compressed",
)

for j, (name, cfg) in enumerate(SWEEPS.items()):
    df = data[name]
    colours = dict(
        zip(cfg["values"], sweep_colours(cfg["palette"], len(cfg["values"])))
    )

    for value, colour in colours.items():
        sub = df[np.isclose(df[name], value)]

        for vpm, ls in [(0, "-"), (VPM_EI[1], ":")]:
            g = sub[sub.vPM_EI == vpm].sort_values("nvPM_EI")
            for i, (col, _, _) in enumerate(ROWS):
                axs[i, j].plot(g.nvPM_EI, g[col], color=colour, ls=ls, lw=1)

        # Analytical complete sublimation point: independent of the microphysics
        t_an = sub.t_subl_analytic.iloc[0]
        if np.isfinite(t_an):
            axs[-1, j].plot(
                [T_SUBL_X], [t_an], color=colour,
                transform=axs[-1, j].get_yaxis_transform(), **T_SUBL_MARK,
            )

    # Lifetimes beyond the jet-phase validity limit
    axs[-1, j].axhspan(JET_PHASE_LIMIT_S, 1e3, color="0.93", lw=0, zorder=-1)

    # Per-column legend for the swept parameter
    handles = [
        Line2D([], [], color=c, lw=1.5, label=cfg["fmt"](v))
        for v, c in colours.items()
    ]
    axs[-1, j].legend(
        handles=handles,
        title=cfg["title"],
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.38),
        fontsize="x-small",
        title_fontsize="small",
        # frameon=False,
        handlelength=1.2,
        columnspacing=0.8,
    )
    axs[-1, j].set_xlabel(r"nvPM EI (kg$^{-1}$)", fontsize="small")
    axs[-1, j].tick_params(labelbottom=True)

# Row formatting
for i, (_, ylabel, yscale) in enumerate(ROWS):
    axs[i, 0].set_ylabel(ylabel, fontsize="small")
    axs[i, 0].set_yscale(yscale)

axs[0, 0].set_ylim(3e10, 3e16)
axs[0, 0].set_yticks(np.logspace(11, 16, 6))
axs[-1, 0].set_ylim(1, 500)

for ax in axs.flat:
    ax.set_xscale("log")
    ax.set_xlim(1e11, 1e16)
    ax.tick_params(labelsize="x-small")

# Panel letters, row-major
for ax, char in zip(axs.flat, "abcdefghijkl"):
    ax.text(0.0, 1.02, f"({char})", transform=ax.transAxes,
            fontsize="small", va="bottom", ha="left")

# Shared line-style key
fig.legend(
    handles=[
        Line2D([], [], color="k", ls="-", lw=1, label="Non-volatile activation only"),
        Line2D([], [], color="k", ls=":", lw=1, label="Including volatile activation"),
        Line2D([], [], color="k", **{**T_SUBL_MARK, "ms": 4},
               label=r"Analytical $t_\mathrm{subl}$ (equation 15)"),
    ],
    loc="outside upper center",
    ncol=3,
    fontsize="x-small",
    # frameon=False,
)

fig.savefig("paper/output/fig05_sensitivity.pdf")
# %%
