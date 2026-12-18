# transitrails

Code for two papers on transient contrails, the short-lived contrails that
form behind aircraft and sublimate within about a minute:

- **Part 1, Observations:** contrail detections from ground-based cameras at
  two sites, COBALT and SIRTA.
- **Part 2, Modelling:** a plume mixing model of contrail formation and
  sublimation, compared with the camera observations and Sentinel-2 imagery.

<!-- TODO: add both paper citations once available. -->

Archived on Zenodo: [doi:10.5281/zenodo.25394257](https://doi.org/10.5281/zenodo.25394257)
(all versions; v1.0.0, the version used for the papers, is
[doi:10.5281/zenodo.25394258](https://doi.org/10.5281/zenodo.25394258)). The data
are in a separate deposit (see [Data](#data)).

The repository holds:

| Folder | Contents |
| --- | --- |
| `src/transitrails/` | The installable library: the contrail model (`model/`), camera detection and geolocation (`camera/`), and shared helpers (Schmidt–Appleman criterion, ceilometer cloud flags, day-block bootstrap, data paths). |
| `jobs/` | Batch scripts that turn camera images and flight data into detections and samples (see [Pipeline](#pipeline)). |
| `labeller/` | A small browser tool used to hand-label the stratified validation sample. |
| `paper/` | One script per figure or table in the papers (see [Figures and tables](#figures-and-tables)). |

## Installation

```bash
git clone https://github.com/ogad/transitrails.git
cd transitrails
pip install -e ".[paper]"
```

Install in editable mode (`-e`) from the clone: the scripts find the
repository through the installed package. The code was developed and run with
Python 3.13 on Linux.

The scripts that need the camera archives or flight data (`cam_examples`,
`detection_workflow`, `example_images`, `winds`) and the pipeline in `jobs/`
also need [arguslib](https://github.com/EdGrrr/arguslib) and its dependencies:

```bash
pip install -e ".[paper,flights]"
```

## Data

The code reads from two folders, each set by an environment variable:

| Variable | Default | Contents |
| --- | --- | --- |
| `TRANSITRAILS_OUTPUT` | `jobs/output/` | Everything this project derives: detections, measured lengths, meteorology at the detections, stratified samples and their labels, ceilometer summaries and model lookup tables. The Zenodo deposit holds the part of it that the paper scripts read. |
| `TRANSITRAILS_RAW` | `data/raw/` | Third-party inputs, in the subfolders listed below. |

To reproduce the figures and tables, download the Zenodo deposit
([doi:10.5281/zenodo.25390568](https://doi.org/10.5281/zenodo.25390568)) into
`TRANSITRAILS_OUTPUT`. Some scripts also need
third-party inputs in `TRANSITRAILS_RAW`:

| Script | Needs |
| --- | --- |
| `ceilometer_response`, `detection_performance` | SIRTA ceilometer, LIDARNET |
| `obs_model_comparison`, `sat_lifetimes` | Woldhuis et al. (2026) |
| `example_images` | camera archives, flight data, Sentinel-2, Woldhuis et al. (2026) |
| `cam_examples`, `detection_workflow` | camera archives, flight data |
| `winds` | flight data (Mode-S) |

The ceilometer data are not redistributed. The cloud-base series are rebuilt
from the raw files on first use and cached in `TRANSITRAILS_OUTPUT`.

The folders are:

| Subfolder | Source |
| --- | --- |
| `transients/` | Camera image archives. Not distributed. |
| `sentinel2_tci/` | Sentinel-2 true-colour images (Copernicus). |
| `ceilometer/sirta/sirta-lufft-chm15k_B/` | SIRTA CHM15k ceilometer files. |
| `lidarnet_low_cloud/boscombe-down/` | Met Office LIDARNET cloud base. |
| `woldhuis2026/` | `landsat_sentinel_collocations_20260216.csv`, the Sentinel-2/Landsat–IAGOS collocations of Woldhuis et al. (2026), from the code release [doi:10.4121/a1e4d5b4-5af2-4a13-8152-a1e8d49c297f.v1](https://doi.org/10.4121/a1e4d5b4-5af2-4a13-8152-a1e8d49c297f.v1) (CC BY 4.0). |

The apparent lifetimes of the annotated Sentinel-2 contrails are not in that
table. They are in this repository, in `paper/data/sentinel2_lifetimes.csv`
(CC BY 4.0, derived from the same dataset), joined on `scene_id` and `icao24`.

Flight data (ADS-B and Mode-S, recorded from [adsb.fi](https://adsb.fi)) cannot
be redistributed. The steps that need it are marked below. The deposit is
written by `jobs/make_deposit.py`, which leaves out aircraft positions and
Mode-S state and replaces ICAO addresses with random IDs, the same in every
file. It keeps time, camera, pressure at the aircraft, ERA5 meteorology,
apparent lifetimes and lengths, detection outcomes and the hand labels, which
is all the scripts above need. ERA5 data: Copernicus Climate Change Service
(C3S); see the deposit for the full credits.

## Running the scripts

Run everything from the repository root, either as modules or cell by cell
in an editor that understands `# %%` cells:

```bash
python -m paper.detection_statistics
```

Figures are written to `paper/output/`. The numbers printed for the tables are
also saved in `paper/output/tables/`. Some scripts run a day-block bootstrap
(1000 resamples) and take a long time.

## Figures and tables

### Part 1: Observations

| Label | Script | Output |
| --- | --- | --- |
| Fig. `cam_examples` | `paper/cam_examples.py` | `fig03_advection_alt.pdf`, annotated by hand |
| Table `detection_parameters` | written by hand | |
| Fig. `detection` | `paper/detection_workflow.py` | `fig04.pdf` |
| Fig. `detection_statistics` | `paper/detection_statistics.py` | `fig06.pdf`, `tables/fig06_stats.txt` |
| Table `sac_stats` | `paper/ceilometer_response.py`, `paper/detection_statistics.py` | `tables/ceilometer.tex`, `tables/fig06_stats.txt` |
| Fig. `ceilometer_response` | `paper/ceilometer_response.py` | `detection_rate_vs_visibility.pdf` |
| Table `detection_performance` | `paper/detection_performance.py` | `tables/sample_analysis_rebinned_table{2,3}.tex` |
| Fig. `lengths` | `paper/lengths.py` | `fig07.pdf` |
| Table `issr_stats`, lifetime fits | `paper/lifetime_fits.py` | `tables/trail_fitting_*.txt` |
| Fig. `winds` | `paper/winds.py` (needs Mode-S data) | `wind_comparison.pdf` |
| Fig. `local_e_folding` | `paper/local_e_folding.py` | `local_efolding.pdf` |

### Part 2: Modelling

| Label | Script | Output |
| --- | --- | --- |
| Fig. `schematic_mixing` | `paper/schematic_mixing.py` | `schematic_rev_log_and_lin.pdf` |
| Fig. `model_examples` | `paper/model_examples.py` | `fig02_adj.pdf` |
| Fig. `tsubl_heatmap` | `paper/tsubl_heatmap.py` | `fig_tsubl_heatmap.pdf` |
| Fig. `model_sensitivity` | `paper/model_sensitivity.py` | `fig05_sensitivity.pdf` |
| Fig. `example_images` | `paper/example_images.py` | `example_images*.pdf` |
| Fig. `obs_model_comparison` | `paper/obs_model_comparison.py` | `fig_obs_model_comparison.pdf` |
| Fig. `distribution_check` | `paper/lengths.py` | `fig07_tsubl.pdf` |
| Fig. `obs_inferred_rhi` | `paper/obs_inferred_rhi.py` | `fig_sat_retrieval_interval_model.pdf` |
| Fig. S1 (supplement) | `paper/sat_outlier_images.py` | `fig_sat_outlier_images.pdf` |
| Fig. S2 (supplement) | `paper/sat_outlier_images.py` | `fig_sat_outlier_images_cirrus.pdf` |

Supporting scripts:

| Script | Purpose |
| --- | --- |
| `paper/bi_exponential.py` | Bi-exponential lifetime likelihood and fit windows, shared by the lifetime scripts. |
| `paper/beta_eff_bias.py` | Parameter sweeps behind the effective mixing exponent. |
| `paper/lifetime_shape_tests.py` | Alternative lifetime distributions (power law, fit windows). |
| `paper/tsubl_mode_split.py` | Splits detections into the two lifetime modes by predicted sublimation time. |
| `paper/sat_lifetimes.py`, `paper/sat_retrieval_cv.py` | Sentinel-2 lifetimes and cross-validation of the humidity retrieval. |
| `paper/baseline.py`, `paper/model_helpers.py` | Shared ambient state and model helpers. |

## Pipeline

The Zenodo deposit holds the outputs of these steps, so you only need to rerun
them to rebuild it from the raw inputs. Steps marked † need the camera
archives or flight data, which are not distributed.

1. **Detect contrails** in the camera images: `jobs/detection_script.py`
   (SIRTA), `jobs/detection_script_cobalt.py` (COBALT). †
2. **Measure detections** along each aircraft's track:
   `jobs/measure_detection_length.py`. †
3. **Sample meteorology.** `jobs/generate_met_data_template.py` and
   `jobs/generate_counterfactual_met_data_template.py` write aircraft
   positions for the detections and for a counterfactual sample of all
   overpasses. ERA5 (137-level) is sampled at these positions on JASMIN.
   <!-- TODO: add the JASMIN ERA5 sampling script. --> `jobs/join_detections.py`,
   `jobs/join_counterfactual.py` and `jobs/add_counterfactual_camera.py`
   merge the results. †
4. **Model lookup table:** `jobs/rhi_t_beta_tau_lookup.py`.
5. **Validation sample:** `jobs/stratified_sample.py` (with
   `stratified_topup.py`, `stratified_resample_sirta.py` and
   `stratified_topup_cobalt.py`) draws a stratified sample.
   `jobs/make_sample_image_files.py` extracts its images, which are labelled
   by hand with `labeller/`. † `jobs/attach_labels.py` adds the labels to the
   samples (`labelled_sample_{sirta,cobalt}.pq`).

## AI assistance

AI coding assistants were used in writing and packaging parts of this code and
the data documentation. The authors reviewed the code and checked that it
reproduces the published results.

## Licence

MIT; see [LICENSE](LICENSE). Third-party data keep their own licences.
