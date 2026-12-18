# %%
"""Detection performance against the hand-labelled stratified sample (Table 3).

Design
------
Frames were sampled in 12 strata per site: cloud (ceilometer) x SAC status x
algorithm outcome (Det / NoDet). Results are reported in 12 analysis *cells*
with the same three factors, with cloud defined as in Table 2 / Fig. 3
(ceilometer cloud base, transitrails.ceilometer). Both samples are now drawn
on that definition. (The code keeps sampling and analysis definitions
separate: the earlier SIRTA samples were stratified on the CHM15k *vertical
visibility*, which is empty under most mid- and high-level cloud, and
SAMPLING_CLOUD lets such a sample still be analysed with design weights.)
The SAC strata were drawn on a threshold that passed RHi to pycontrails as
liquid RH (transitrails.sac); cells use the corrected threshold, so cells and
strata differ for frames near T_SAC.

Each cell's contrail rate is a design-weighted mean over its labelled frames,
weighting each frame by its sampling stratum (N_s / n_s), which is unbiased for
any cell because, within a stratum, the frames are a random sample. Cell
populations come from the census: detections (Det cells) and the
counterfactual flights scaled to all images (NoDet cells), both classified by
the analysis cloud definition. Everything is restricted to the analysis window
and daylight. Uncertainty is a day-block bootstrap (transitrails.day_bootstrap)
that recomputes weights, rates and populations in every replicate.

Naming: a "Vis_" prefix means cloud *was* detected in the hour (the sampler's
convention, from vis_range.notnull()); "NotVis_" means no cloud.
"""
from transitrails.paths import OUTPUT_DIR, TABLES_DIR
from transitrails.record import Tee
import numpy as np
import pandas as pd

from transitrails.sac import t_crit_sac, t_crit_sac_as_sampled
from transitrails.camera import get_number_of_images
from transitrails.camera.daylight import ANALYSIS_WINDOW, MIN_SUN_ELEVATION_DEG, analysis_images, image_index, in_analysis
from transitrails.day_bootstrap import DayBootstrap
from transitrails import ceilometer
from transitrails.model.core.thermodynamics import p_i_0_murphy_koop

pd.set_option("display.width", 1000)

WELL_BELOW_SAC_K = -5.0


NODET_BINS = [
    "Vis_VerySAC_NoDet",
    "Vis_JustSAC_NoDet",
    "Vis_NotSAC_NoDet",
    "NotVis_VerySAC_NoDet",
    "NotVis_JustSAC_NoDet",
    "NotVis_NotSAC_NoDet",
]

ALL_BINS = [
    "Vis_JustSAC_Det",
    "Vis_JustSAC_NoDet",
    "Vis_VerySAC_Det",
    "Vis_VerySAC_NoDet",
    "Vis_NotSAC_Det",
    "Vis_NotSAC_NoDet",
    "NotVis_JustSAC_Det",
    "NotVis_JustSAC_NoDet",
    "NotVis_VerySAC_Det",
    "NotVis_VerySAC_NoDet",
    "NotVis_NotSAC_Det",
    "NotVis_NotSAC_NoDet",
]


def _resolve_outdir():
    return OUTPUT_DIR


# ---- ceilometer cloud definitions --------------------------------------------
# Both samples are now stratified on the cloud definition used for analysis
# (transitrails.ceilometer: lowest cloud base in the hour). The sampling and
# analysis definitions are kept separate in the code so that a sample drawn on
# a different definition can still be analysed with design weights.
SAMPLING_CLOUD = {"sirta": "cloud_base", "cobalt": "cloud_base"}
_CLOUD_CACHE = {}


def _cloud_series(name, definition):
    k = (name, definition)
    if k not in _CLOUD_CACHE:
        if definition == "cloud_base":
            _CLOUD_CACHE[k] = ceilometer.cloud_base(name)
        elif definition == "vertical_visibility" and name == "sirta":
            _CLOUD_CACHE[k] = ceilometer.sirta_vertical_visibility()
        else:
            raise ValueError(k)
    return _CLOUD_CACHE[k]


def cloud_prefixes(name, times, outdir=None):
    """("Vis"/"NotVis" by the sampling definition, "Vis"/"NotVis" by the analysis
    definition) for each time. "Vis" = cloud detected."""
    samp_def = SAMPLING_CLOUD[name]
    if samp_def == "vertical_visibility":   # the earlier SIRTA stratification
        samp_cloud = pd.notnull(ceilometer.lookup(_cloud_series(name, samp_def), times))
    else:
        samp_cloud = ceilometer.is_cloudy(name, times, _cloud_series(name, samp_def))
    ana_cloud = ceilometer.is_cloudy(name, times, _cloud_series(name, "cloud_base"))
    return np.where(samp_cloud, "Vis", "NotVis"), np.where(ana_cloud, "Vis", "NotVis")


# ---- SAC ------------------------------------------------------------------------
def _compute_delta_t_sac(df, eta=0.3, as_sampled=False):
    """T - T_SAC, with RHi from ERA5 q and t and G(p) (transitrails.sac).

    as_sampled=True gives the threshold the strata were drawn on, which passed
    RHi to pycontrails as if it were liquid RH (0.5-3 K too warm): use it for
    the sampling strata (design weights) only. Analysis cells use the
    corrected threshold, so frames can sit in a different SAC cell from the
    stratum they were drawn from, as for cloud."""
    p_wv = df["pressure"] * df["q"] / (0.622 + (1 - 0.622) * df["q"]) * 100.0
    rhi = p_wv / p_i_0_murphy_koop(df["t"])
    f = t_crit_sac_as_sampled if as_sampled else t_crit_sac
    return df["t"] - f(df["t"], rhi, df["pressure"] * 100.0, eta=eta)


def _sac_class(delta_t_sac, deg_below=WELL_BELOW_SAC_K):
    return np.where(
        delta_t_sac.between(deg_below, 0), "JustSAC",
        np.where(delta_t_sac < deg_below, "VerySAC", "NotSAC"),
    )


# ---- populations ------------------------------------------------------------------
def population(name, outdir, deg_below=WELL_BELOW_SAC_K):
    """Row-level census for the site, daylight and analysis window only: every
    detection, and every counterfactual flight (scaled later to all images),
    each with its time, sampling stratum and analysis cell. Detected
    counterfactual flights carry no stratum or cell but count towards the total."""
    if name == "sirta":
        df_det = pd.read_parquet(outdir / "measured_detections_sirta_xarray.pq")
        df_met = pd.read_parquet(outdir / "detection_meteorology_sirta_xarray.pq")
        df_det = df_det.merge(df_met, on=["icao", "time"], how="left", suffixes=("", "_met"))
        df_det["camera"] = "srf02-01"
        df_cf = pd.read_parquet(outdir / "counterfactual_meteorology_sirta.pq")
        cf_time_col = "date" if "date" in df_cf.columns else "time"
        cams = ["srf02-01"]
    else:
        dfs_cob = []
        for cam in ["3-7", "5-1", "5-3", "5-4"]:
            d_c = pd.read_parquet(outdir / f"measured_detections_cobalt_{cam}_xarray.pq")
            d_m = pd.read_parquet(outdir / f"detection_meteorology_cobalt_{cam}_xarray.pq")
            d = d_c.merge(d_m, on=["icao", "time"], how="left", suffixes=("", "_met"))
            dfs_cob.append(d.assign(camera=cam))
        df_det = pd.concat(dfs_cob, ignore_index=True)
        df_cf = pd.read_parquet(outdir / "counterfactual_meteorology_cobalt.pq")
        cf_time_col = "time"
        cams = ["3-7", "5-1", "5-3", "5-4"]

    df_det = df_det[in_analysis(df_det["time"], df_det["camera"])].reset_index(drop=True)
    df_cf = df_cf[in_analysis(df_cf[cf_time_col], df_cf["camera"])].reset_index(drop=True)

    # Match counterfactual against detections, to the second (as stratified_sample.py)
    det_ids = df_det["icao"].str.cat(df_det["time"].dt.strftime("%Y-%m-%dT%H%M%S"))
    cf_ids = df_cf["icao"].str.cat(df_cf[cf_time_col].dt.strftime("%Y-%m-%dT%H%M%S"))
    is_det = cf_ids.isin(det_ids).to_numpy()

    # SAC class as sampled (strata) and corrected (cells); see _compute_delta_t_sac
    det_sac_s = _sac_class(_compute_delta_t_sac(df_det, as_sampled=True), deg_below)
    cf_sac_s = _sac_class(_compute_delta_t_sac(df_cf, as_sampled=True), deg_below)
    det_sac = _sac_class(_compute_delta_t_sac(df_det), deg_below)
    cf_sac = _sac_class(_compute_delta_t_sac(df_cf), deg_below)
    det_samp, det_ana = cloud_prefixes(name, df_det["time"], outdir)
    cf_samp, cf_ana = cloud_prefixes(name, df_cf[cf_time_col], outdir)

    cf_bin = np.char.add(np.char.add(cf_samp, "_"), np.char.add(cf_sac_s, "_NoDet")).astype(object)
    cf_cell = np.char.add(np.char.add(cf_ana, "_"), np.char.add(cf_sac, "_NoDet")).astype(object)
    cf_bin[is_det] = None
    cf_cell[is_det] = None

    img_t = analysis_images(cams)["time"].to_numpy()
    assert len(img_t) == get_number_of_images(
        "srf02-01" if name == "sirta" else "COBALT", MIN_SUN_ELEVATION_DEG, ANALYSIS_WINDOW
    )
    return dict(
        det_t=df_det["time"].to_numpy(),
        det_bin=np.char.add(np.char.add(det_samp, "_"), np.char.add(det_sac_s, "_Det")).astype(object),
        det_cell=np.char.add(np.char.add(det_ana, "_"), np.char.add(det_sac, "_Det")).astype(object),
        cf_t=df_cf[cf_time_col].to_numpy(), cf_bin=cf_bin, cf_cell=cf_cell,
        img_t=img_t,
    )


# ---- labelled sample ----------------------------------------------------------------
def load(
    name,
    sample_pq,
    deg_below=WELL_BELOW_SAC_K,
    cap_bins=None,
    cap_seed=20261125,
):
    """Labelled frames (daylight, analysis window) with their sampling stratum
    ("bin") and analysis cell ("cell"), and the site's census.

    `sample_pq`: the stratified sample with its hand labels in `label`
    (jobs/attach_labels.py).

    `cap_bins`: {sampled bin: n} keeps a seeded random n of the frames drawn into
    that bin, chosen without reference to labels, so the retained frames are
    still a random sample of the bin."""
    outdir = _resolve_outdir()
    df = pd.read_parquet(sample_pq)
    for b, n_keep in (cap_bins or {}).items():
        in_bin = df.index[df["bin"] == b]
        keep = np.random.default_rng(cap_seed).choice(in_bin, size=min(n_keep, len(in_bin)), replace=False)
        df = df.drop(index=in_bin.difference(keep)).reset_index(drop=True)
        print(f"{name}: {b}: kept a random {len(keep)} of {len(in_bin)} sampled frames")

    # Sampling stratum, as drawn (SAC re-derived with the threshold the samples
    # were drawn on, which reproduces the stored strata)
    parts = df["bin"].str.split("_", expand=True)
    sac_s = _sac_class(_compute_delta_t_sac(df, as_sampled=True), deg_below)
    n_mismatch = int((sac_s != parts[1].to_numpy()).sum())
    if n_mismatch:
        print(f"{name}: WARNING {n_mismatch} frames' re-derived SAC stratum differs from the stored one")
    df["bin"] = parts[0] + "_" + sac_s + "_" + parts[2]
    df["delta_t_sac"] = _compute_delta_t_sac(df)

    # Daylight frames only. Within each stratum these are a random sample of the
    # stratum's daylight population.
    if name == "sirta":
        df["camera"] = "srf02-01"
    else:
        cams = image_index(["3-7", "5-1", "5-3", "5-4"]).drop_duplicates(["icao", "time"])
        df = df.drop(columns=["camera"], errors="ignore").merge(cams, on=["icao", "time"], how="left")
        df["camera"] = df["camera"].fillna("5-1")  # a handful of ambiguous pairs; cameras ~40 km apart
    n0 = len(df)
    df = df[in_analysis(df["time"], df["camera"])].reset_index(drop=True)
    print(f"{name}: {n0 - len(df)} of {n0} sampled frames dropped (sun < {MIN_SUN_ELEVATION_DEG} deg)")

    # Analysis cell: cloud by the analysis definition, SAC by the corrected threshold
    _, ana = cloud_prefixes(name, df["time"], outdir)
    p2 = df["bin"].str.split("_", expand=True)
    sac_c = pd.Series(_sac_class(df["delta_t_sac"], deg_below), index=df.index)
    print(f"{name}: {(sac_c != p2[1]).sum()} of {len(df)} frames change SAC class under the corrected threshold")
    df["cell"] = pd.Series(ana, index=df.index) + "_" + sac_c + "_" + p2[2]
    moved = (df["cell"] != df["bin"]).sum()
    if moved:
        print(f"{name}: {moved} of {len(df)} frames are in a different cell from their sampling stratum")

    n_unlab, n_unsure = int(df.label.isna().sum()), int(df.label.eq("unsure").sum())
    if n_unlab or n_unsure:
        print(f"{name}: leaving out {n_unlab} unlabelled and {n_unsure} 'unsure' frames")
    return df, population(name, outdir, deg_below)


# ---- estimation + day-block bootstrap ------------------------------------------------
def bootstrap(df, pop):
    """Design-weighted cell estimates with a day-block bootstrap.

    Each replicate resamples calendar days, and everything is summed over that
    same draw: labelled frames (n, k by stratum x cell), detections and
    counterfactual flights (stratum populations, for the weights; cell
    populations, for the table), and images. Cell populations are normalised to
    the known total number of flights, so N on 'all' is the census count and
    only the composition is uncertain. Row 0 is the full-data point estimate.

    Returns (results by group, per-cell table of the point estimates).
    """
    nb = len(ALL_BINS)
    idx = {b: i for i, b in enumerate(ALL_BINS)}
    to_idx = lambda names: np.array([idx.get(b, -1) if isinstance(b, str) else -1 for b in names])
    det = np.array([b.endswith("_Det") for b in ALL_BINS])

    lab = df[df.label.isin(["contrail", "no_contrail"])]
    bs = DayBootstrap(pop["img_t"], pop["det_t"], pop["cf_t"], lab["time"])

    # labelled frames by (stratum s, cell c)
    sc = to_idx(lab["bin"]) * nb + to_idx(lab["cell"])
    n_sc = bs.total(lab["time"], bins=sc, n_bins=nb * nb).reshape(-1, nb, nb)
    k_sc = bs.total(lab["time"], weights=lab["label"].eq("contrail"), bins=sc, n_bins=nb * nb).reshape(-1, nb, nb)

    n_img, n_cf = bs.total(pop["img_t"]), bs.total(pop["cf_t"])

    def census(det_names, cf_names):
        d = bs.total(pop["det_t"], bins=to_idx(det_names), n_bins=nb)
        c = bs.total(pop["cf_t"], bins=to_idx(cf_names), n_bins=nb)
        return np.where(det[None, :], d, c / n_cf[:, None] * n_img[:, None])

    N_s = census(pop["det_bin"], pop["cf_bin"])     # stratum populations (sampling definition)
    N_c = census(pop["det_cell"], pop["cf_cell"])   # cell populations (analysis definition)
    N_c = N_c * (n_img[0] / N_c.sum(axis=1))[:, None]  # census total

    n_s = n_sc.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        w_s = np.where(n_s > 0, N_s / n_s, 0.0)                 # design weight per stratum
        num = np.einsum("rs,rsc->rc", w_s, k_sc)
        den = np.einsum("rs,rsc->rc", w_s, n_sc)
        P = np.where(den > 0, num / den, np.nan)
    if np.isnan(P[0]).any():
        print("WARNING: cells with no labelled frames:", [ALL_BINS[i] for i in np.flatnonzero(np.isnan(P[0]))])
    P = np.where(np.isnan(P), np.nan_to_num(P[0])[None, :], P)  # empty cell in a replicate -> point p

    POS, NEG = N_c * P, N_c * (1 - P)

    parts = pd.Series(ALL_BINS).str.split("_", expand=True)
    vis = np.where(parts[0] == "Vis", "NotVis", "Vis")  # flip: "Vis" prefix = cloud detected
    sac = parts[1].to_numpy()
    groups = {
        "all": np.ones(nb, bool),
        "Cloud": vis == "NotVis",
        "No cloud": vis == "Vis",
        "NotSAC": sac == "NotSAC",
        "JustSAC": sac == "JustSAC",
        "VerySAC": sac == "VerySAC",
        # SAC satisfied (just- and well-below together), and that without cloud,
        # for the human-visible rows of the detection statistics table (Table 2)
        "SAC": sac != "NotSAC",
        "sac_nocloud": (sac != "NotSAC") & (vis == "Vis"),
        # well-below-SAC, split by cloud — the cells that isolate detectability
        "wb_nocloud": (sac == "VerySAC") & (vis == "Vis"),
        "wb_cloud": (sac == "VerySAC") & (vis == "NotVis"),
    }
    res = {}
    for g, gm in groups.items():
        dd, nd = gm & det, gm & ~det
        TP, FP = POS[:, dd].sum(1), NEG[:, dd].sum(1)
        FN, TN = POS[:, nd].sum(1), NEG[:, nd].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            res[g] = dict(
                N=TP + FP + FN + TN,  # exactly n_total on 'all'; varies on subgroups
                TP=TP, FP=FP, FN=FN, TN=TN,
                precision=TP / (TP + FP),
                recall=TP / (TP + FN),
                base_rate=(TP + FN) / (TP + FP + FN + TN),
            )
    cells = pd.DataFrame(
        {"n": n_sc[0].sum(axis=0), "k": k_sc[0].sum(axis=0), "p_weighted": P[0], "N": N_c[0]},
        index=ALL_BINS,
    ).sort_index()
    return res, cells


# ---- formatting -----------------------------------------------------------
def kfmt(x):
    ax = abs(x)
    if ax >= 1e5:
        return f"{x/1e3:.0f}k"
    if ax >= 1e4:
        return f"{x/1e3:.1f}k"
    if ax >= 1e3:
        return f"{x/1e3:.2f}k"
    return f"{x:.0f}"

def fmt(a, dp=0, scale=1.0):
    pt = scale * a[0]
    lo, hi = scale * np.nanpercentile(a[1:], [2.5, 97.5])
    # CIs with an en dash, as in the other tables (commas are kept for the
    # engine-efficiency sensitivity ranges, which are not confidence intervals)
    return rf"{pt:.{dp}f} \scriptsize{{({lo:.{dp}f}--{hi:.{dp}f})}}"

def fmt_kci(a):
    lo, hi = np.nanpercentile(a[1:], [2.5, 97.5])
    return rf"{kfmt(a[0])} \scriptsize{{({kfmt(lo)}--{kfmt(hi)})}}"


def data_row(s, label="", n_exact=False):
    n = kfmt(s["N"][0]) if n_exact else fmt_kci(s["N"])
    return (
        f"{label:<30}& {n} "
        f"& {kfmt(s['TP'][0])} & {kfmt(s['FP'][0])} & {kfmt(s['FN'][0])} & {kfmt(s['TN'][0])} "
        f"& {fmt(s['precision'], scale=100)} & {fmt(s['recall'], scale=100)} "
        f"& {fmt(s['base_rate'], dp=1, scale=100)} \\\\"
    )


def section_row(label, cam):
    head = f"{label} ({cam})" if label else cam
    return rf"\multicolumn{{9}}{{l}}{{{head:<30}}}\\"


SAC = {
    "NotSAC": r"\(T_\text{amb} > T_\text{SAC}\)",
    "JustSAC": rf"\(T_\text{{SAC}} \ge T_\text{{amb}} > T_\text{{SAC}} - {abs(WELL_BELOW_SAC_K):g}~\unit{{K}}\)",
    "VerySAC": rf"\(T_\text{{SAC}}-{abs(WELL_BELOW_SAC_K):g}~\unit{{K}} \ge T_\text{{amb}}\)",
}


def print_body(R):
    out = [
        # N for 'all' is the census count (exact), so it carries no interval
        data_row(R["COBALT"]["all"], "COBALT", n_exact=True),
        r"\midrule",
        data_row(R["SIRTA"]["all"], "SIRTA", n_exact=True),
        r"\midrule\midrule",
    ]
    for cam in ["COBALT", "SIRTA"]:
        out += [
            section_row("Ceilometer cloud", cam),
            data_row(R[cam]["Cloud"], "Cloud"),
            data_row(R[cam]["No cloud"], "No cloud"),
            r"\midrule\midrule" if cam == "SIRTA" else r"\midrule",
        ]
    for cam in ["COBALT", "SIRTA"]:
        out.append(section_row("SAC status", cam))
        out += [data_row(R[cam][k], SAC[k]) for k in ["NotSAC", "JustSAC", "VerySAC"]]
        if cam == "COBALT":
            out.append(r"\midrule")
    out.append(r"\midrule\midrule")
    for cam in ["COBALT", "SIRTA"]:
        out.append(
            section_row(
                rf"No cloud and \(T_\text{{amb}}<T_\text{{SAC}}-{abs(WELL_BELOW_SAC_K):g}~\unit{{K}}\)",
                cam,
            )
        )
        out.append(data_row(R[cam]["wb_nocloud"], ""))
        if cam == "COBALT":
            out.append(r"\midrule")
    print("\n".join(out))


# ---- run ------------------------------------------------------------------
# Samples with their hand labels attached by jobs/attach_labels.py, which also
# records which labelling sessions each site's labels come from.
df_sirta, pop_sirta = load("sirta", OUTPUT_DIR / "labelled_sample_sirta.pq")
df_cobalt, pop_cobalt = load("cobalt", OUTPUT_DIR / "labelled_sample_cobalt.pq")

R, CELLS = {}, {}
R["SIRTA"], CELLS["SIRTA"] = bootstrap(df_sirta, pop_sirta)
R["COBALT"], CELLS["COBALT"] = bootstrap(df_cobalt, pop_cobalt)

print("=== Per analysis cell: labelled frames (n), contrails (k), design-weighted rate, population (N) ===")
for cam in ["SIRTA", "COBALT"]:
    print(f"\n{cam}:")
    print(CELLS[cam].round(4).to_string())

print("\n=== LaTeX Table 3 Body ===")
with Tee(TABLES_DIR / "sample_analysis_rebinned_table3.tex"):
    print_body(R)


# %%
# Human-visible share of SAC-satisfying flights (base rate, (TP + FN) / N), for
# the detection statistics table (Table 2, tab:sac_stats). Same cloud
# definition as that table's cloud-free block (transitrails.ceilometer).
def _pct(a, dp=0):
    pt = 100 * a[0]
    lo, hi = 100 * np.nanpercentile(a[1:], [2.5, 97.5])
    return f"{pt:.{dp}f} ({lo:.{dp}f}--{hi:.{dp}f})"


# (group, row label, decimal places as in that block of Table 2)
T2_ROWS = [
    ("SAC", r"Flights with \(T < T_\text{SAC}\) with contrail visible to labeller", 1),
    ("VerySAC", r"Flights with \(T < (T_\text{SAC} - \text{5~K})\) with contrail visible to labeller", 1),
    ("sac_nocloud", r"[cloud-free] Flights with \(T < T_\text{SAC}\) with contrail visible to labeller", 0),
    ("wb_nocloud", r"[cloud-free] Flights with \(T < (T_\text{SAC} - \text{5~K})\) with contrail visible to labeller", 0),
]
print("\n=== Table 2 rows: human-visible base rate (%) ===")
tee = Tee(TABLES_DIR / "sample_analysis_rebinned_table2.tex")
for g, label, dp in T2_ROWS:
    print(f"{label} & {_pct(R['COBALT'][g]['base_rate'], dp)} & {_pct(R['SIRTA'][g]['base_rate'], dp)} \\\\")
tee.close()


# %%
def rates(res):
    br_wb_nc = res["wb_nocloud"]["base_rate"]  # base rate: well-below-SAC, no cloud
    br_wb_cl = res["wb_cloud"]["base_rate"]  # base rate: well-below-SAC, cloudy
    rec_nc = res["No cloud"]["recall"]  # recall in the no-cloud set

    derived = {
        # of contrails that formed and aren't obscured, the share too faint/small to see
        "Undetectability": 1 - br_wb_nc,
        # of human-visible contrails, the share the algorithm misses
        "Omission": 1 - rec_nc,
        # how much cloud knocks down the visible rate (0 = cloud hides nothing)
        "Obscuration": 1 - br_wb_cl / br_wb_nc,
    }

    out = {}
    for name, arr in derived.items():
        pt = 100 * arr[0]  # point estimate = draw 0
        lo, hi = 100 * np.percentile(arr[1:], [2.5, 97.5])  # 95% CI from the rest
        out[name] = (pt, lo, hi)
    return out


for cam in ["COBALT", "SIRTA"]:
    print(cam)
    for name, (pt, lo, hi) in rates(R[cam]).items():
        print(f"  {name:<16} {pt:5.1f}%  ({lo:.1f}, {hi:.1f})")
# %%
