"""Attach the hand labels to the stratified samples.

    python jobs/attach_labels.py

Writes OUTPUT_DIR/labelled_sample_{sirta,cobalt}.pq: stratified_sample_<site>.pq
with a `label` column (contrail / no_contrail; missing if the frame was never
labelled). paper/detection_performance.py reads these files.

Labels were made in several sessions, each from its own image file, so a frame
is identified by its (icao, time): the PNG name <nc stem>_NNNNN.png gives frame
NNNNN of that image file, and the file's index (transitrails.sample_index) gives
its icao and time. A frame labelled more than once (in a session or across
sessions, in the order listed below) keeps its last label.
"""
from pathlib import Path

import pandas as pd

from transitrails.paths import OUTPUT_DIR
from transitrails.sample_index import sample_index

O = OUTPUT_DIR
# Run2: joint relabelling session (2026-11-24, both sites interleaved, all 2400
# frames) on the samples redrawn that day; copied from
# labeller/site_relabel_2026-11/labels.csv. The 2025 samples and their labels
# (Run0 COBALT, Run1 SIRTA) are in jobs/output/archive/ (*_3-7cf.*, *_fixedG.*).
RUN2 = O / "sample_labels_Run2.csv"
LABEL_SOURCES = {
    # SIRTA was redrawn on the cloud-base definition on 2026-11-25
    # (jobs/stratified_resample_sirta.py; previous samples in archive/*_vv.pq).
    # Its frames carry labels from three sessions, all blind to strata: Run2
    # (shown from sample_sirta.nc), the Run2 top-up (sample_sirta_topup.nc), and
    # Run3, the new frames (sample_sirta_cbhnew.nc), copied from
    # labeller/site_sirta_cbh_2026-11.
    "sirta": [
        (O / "sample_sirta.nc", RUN2),
        (O / "sample_sirta_topup.nc", O / "sample_labels_Run2_topup.csv"),
        (O / "sample_sirta_cbhnew.nc", O / "sample_labels_Run3_sirta.csv"),
    ],
    # COBALT was topped up to 100 daylight frames per cell on 2026-11-26
    # (jobs/stratified_topup_cobalt.py; the 87 frames lost to the daylight cut
    # are replaced). Labels: Run2 (sample_cobalt.nc) and the top-up, Run3
    # (sample_cobalt_topup.nc), copied from labeller/site_cobalt_topup_2026-11.
    "cobalt": [
        (O / "sample_cobalt.nc", RUN2),
        (O / "sample_cobalt_topup.nc", O / "sample_labels_Run3_cobalt.csv"),
    ],
}


def frame_id(icao, time):
    return icao.str.cat(pd.to_datetime(time).dt.strftime("%Y-%m-%dT%H%M%S"))


def labels_by_frame(sources):
    """Last label of each frame, indexed by frame id."""
    labs = []
    for nc, csv in sources:
        idx = sample_index(nc)  # icao, time per frame (the images are not needed)
        lab = pd.read_csv(csv).drop_duplicates("png", keep="last")
        m = lab.png.str.extract(rf"^{Path(nc).stem}_(\d+)\.png$")[0]
        lab = lab[m.notna()].copy()
        pos = m.dropna().astype(int).to_numpy()
        lab["id"] = frame_id(pd.Series(idx.icao.values[pos], index=lab.index),
                             pd.Series(idx.time.values[pos], index=lab.index))
        labs.append(lab)
    lab = pd.concat(labs, ignore_index=True).drop_duplicates("id", keep="last")
    return lab.set_index("id")["label"]


def main():
    for site, sources in LABEL_SOURCES.items():
        df = pd.read_parquet(O / f"stratified_sample_{site}.pq")
        df["label"] = frame_id(df.icao, df.time).map(labels_by_frame(sources))
        df.to_parquet(O / f"labelled_sample_{site}.pq")
        print(f"{site}: {df.label.notna().sum()} of {len(df)} frames labelled -> labelled_sample_{site}.pq")


if __name__ == "__main__":
    main()
