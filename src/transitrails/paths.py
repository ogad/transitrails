"""Where transitrails reads and writes data.

Two folders, each overridable with an environment variable:

OUTPUT_DIR  (TRANSITRAILS_OUTPUT, default <repo>/jobs/output)
    Everything this project derives: detections, measured lengths, met
    collocations, stratified samples, labels, ceilometer summaries and model
    lookup tables. The Zenodo deposit unpacks here.

RAW_DIR     (TRANSITRAILS_RAW, default <repo>/data/raw)
    Inputs that are not ours to redistribute, each in its own subfolder:
    camera image archives (transients/), Sentinel-2 true-colour images
    (sentinel2_tci/), SIRTA CHM15k ceilometer files
    (ceilometer/sirta/sirta-lufft-chm15k_B/), LIDARNET cloud base
    (lidarnet_low_cloud/boscombe-down/) and the Woldhuis et al. (2026)
    satellite collocations (woldhuis2026/).

The defaults assume an editable install from a clone of the repository
(``pip install -e .``); with any other install, set both variables.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = Path(os.environ.get("TRANSITRAILS_OUTPUT", REPO_ROOT / "jobs" / "output"))
RAW_DIR = Path(os.environ.get("TRANSITRAILS_RAW", REPO_ROOT / "data" / "raw"))

# Figures, printed table numbers (see transitrails.record.Tee) and caches of the
# paper scripts. These folders are not in git.
PAPER_OUTPUT_DIR = REPO_ROOT / "paper" / "output"
TABLES_DIR = PAPER_OUTPUT_DIR / "tables"
PAPER_CACHE_DIR = REPO_ROOT / "paper" / "cache"

# In a clone, create them so the scripts can save from a fresh checkout.
if (REPO_ROOT / "paper").is_dir():
    for _d in (TABLES_DIR, PAPER_CACHE_DIR):
        _d.mkdir(parents=True, exist_ok=True)
