# Files

| Files | Contents |
| --- | --- |
| `detections_<site>[_<camera>]_<YYYY>_<MM>.nc` (58 files) | Every detection attempt in that month: `icao`, `time`, measured `trail_length_px`, `noise_level`, `max_detectable_length_px`, the rejection flags (`flag_*`), and along-trail profiles (`trail_mask`, `peak_mask`, `peak_xs`, `local_peaks`, `global_peaks`; dimension `y`, pixels along the trail). Attributes give the detection parameters. |
| `measured_detections_<site>[_<camera>]_xarray.pq` | Accepted detections with measured length: `contrail_length_px`, `contrail_length_km`, and apparent lifetime `contrail_lifetime_s`. |
| `detection_meteorology_<site>[_<camera>]_xarray.pq` | ERA5 at the aircraft for each measured detection: `t` (K), `q` (kg kg⁻¹), `u`, `v` (m s⁻¹), at the ERA5 hour `time_round` and the aircraft's `pressure` (hPa, from its barometric altitude). |
| `counterfactual_meteorology_{cobalt,sirta}.pq` | The same for a random sample of 10,000 overhead flights per site, whether or not a contrail was detected. |
| `labelled_sample_{cobalt,sirta}.pq` | The 1,200 flights per site sampled for hand labelling, stratified in `bin` by cloud, Schmidt–Appleman margin and detection outcome, with the hand label of each frame in `label` (`contrail` / `no_contrail`). |
| `observable_lifetime_grid_tau0.10_b1.1_tm0.01.npz` | Modelled observable lifetime (`lt`, s) against ambient temperature (`T_a`, K) and RHi (`RHi_a`). |

Times are UTC. `camera` is `srf02-01` (SIRTA) or `3-7`, `5-1`, `5-3`, `5-4` (COBALT). `icao` values are random identifiers, the same in every file.
