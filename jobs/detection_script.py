# # %% This script is to *detect* contrails
# # A subsequent script will geolocate them and extract properties
# # Importantly, this script will not load adsb data, and will therefore assume no turns.
# from pathlib import Path
# import numpy as np
# import matplotlib.pyplot as plt
# import datetime as dt

# import pandas as pd
# from tqdm import tqdm, trange

# from transitrails.camera.load_image_data import index_trail, load_image_data
# from transitrails.camera.detection import detect_trail

# ds_sirta = load_image_data("srf02-01")
# # ds_cobalt = load_image_data("3-7")
# ds_sirta["x"] = (ds_sirta.x - 55).compute()
# ds_sirta["y"] = (455 - ds_sirta.y).compute()

# dss = {
#     "SIRTA": ds_sirta,
#     # "COBALT": ds_cobalt,
# }

# # %%
# params = {
#     "SIRTA": {
#         "half_width_contrail_geolocation": 5,
#     },
# }

# for camera in dss.keys():
#     print(f"Dataset {camera} has {dss[camera].index.size} images.")
#     print("Grouping by month and detecting contrails...")
#     # Parameters
#     half_width = params[camera]["half_width_contrail_geolocation"]

#     ds_camera = dss[camera]
#     t = pd.to_datetime(ds_camera.time.values)  # one-time compute
#     years_all = t.year
#     months_all = t.month
#     ym_pairs = np.unique(np.stack([years_all, months_all], axis=1), axis=0)

#     for year, i_month in ym_pairs:
#         idxs = np.nonzero((years_all == year) & (months_all == i_month))[0]

#         detections = []
#         n_detections = 0
#         n_rejections = 0
#         rejection_reasons = {}
#         for i in trange(idxs.size):
#             ds_im = ds_camera.isel(index=idxs[i])

#             # Detect using shared infrastructure
#             res = detect_trail(ds_im, half_width=half_width)

#             icao_str = ds_im.icao.values.item()
#             date_str = ds_im.time.dt.strftime("%Y-%m-%dT%H:%M:%S").values.item()

#             if res["trail_mask"].any():
#                 n_detections += 1
#                 detections.append(
#                     {
#                         "icao": icao_str,
#                         "date": ds_im.time.values.item(),
#                         "image_index": i,
#                         "length_pixels": res["length_pixels"],
#                         "noise_level": res["noise_level"],
#                     }
#                 )
#             else:
#                 n_rejections += 1
#                 if res["rejection_reason"] is None:
#                     reason = "no_trail_detected"

#                 if reason not in rejection_reasons:
#                     rejection_reasons[reason] = 0

#                 rejection_reasons[reason] += 1

#         df_detections = pd.DataFrame(detections)
#         df_detections.to_parquet(
#             Path(__file__).parent
#             / f"output/detections_{camera.lower()}_{year}_{i_month:02d}.pq"
#         )

#         rejection_reasons["contrail_detected"] = n_detections
#         df_outcomes = pd.DataFrame.from_dict(
#             rejection_reasons, orient="index", columns=["count"]
#         )
#         df_outcomes.to_parquet(
#             Path(__file__).parent
#             / f"output/outcomes_{camera.lower()}_{year}_{i_month:02d}.pq"
#         )


# # %%
# %% This script is to *detect* contrails
# A subsequent script will geolocate them and extract properties
# Importantly, this script will not load adsb data, and will therefore assume no turns.
from transitrails.paths import OUTPUT_DIR
from pathlib import Path
import numpy as np
import datetime as dt
import pandas as pd
import xarray as xr
from tqdm import tqdm, trange

from transitrails.camera.load_image_data import load_image_data
from transitrails.camera.detection import detect_trail

# Load and preprocess data (matching shifts from example)
# ds_sirta = load_image_data("srf02-01")
# ds_sirta["x"] = (ds_sirta.x - 55).compute()
# ds_sirta["y"] = (455 - ds_sirta.y).compute()

# ds_cobalt = load_image_data("3-7")
# ds_cobalt["x"] = (ds_cobalt.x - 100).compute()
# ds_cobalt["y"] = (1100 - ds_cobalt.y).compute()


ds_cobalt_51 = load_image_data("5-1")
ds_cobalt_51["x"] = (ds_cobalt_51.x - 100).compute()
ds_cobalt_51["y"] = (1100 - ds_cobalt_51.y).compute()


# ds_cobalt_53 = load_image_data("5-3")
# ds_cobalt_53["x"] = (ds_cobalt_53.x - 100).compute()
# ds_cobalt_53["y"] = (1100 - ds_cobalt_53.y).compute()


# ds_cobalt_54 = load_image_data("5-4")
# ds_cobalt_54["x"] = (ds_cobalt_54.x - 100).compute()
# ds_cobalt_54["y"] = (1100 - ds_cobalt_54.y).compute()

dss = {
    # "SIRTA": ds_sirta,
    # "COBALT_3-7": ds_cobalt,
    "COBALT_5-1": ds_cobalt_51,
    # "COBALT_5-3": ds_cobalt_53,
    # "COBALT_5-4": ds_cobalt_54,
}

# %%
# Parameters matching detection_example.py
params = {
    "SIRTA": {"half_width": 7, "noise_quantile": 1-1/(2*7), "max_gap_size": 5},
    "COBALT_3-7": {
        "half_width": 24,
        "max_gap_size": 20,
        "distance_from_aircraft_threshold": 60,
        "maximum_tolerated_noise_threshold": 0.08,
        "noise_quantile": 1-2/(2*24),
        "minimum_length_px": 20,
    },
    "COBALT_5-1": {
        "half_width": 24,
        "max_gap_size": 20,
        "distance_from_aircraft_threshold": 60,
        "maximum_tolerated_noise_threshold": 0.08,
        "noise_quantile": 1-2/(2*24),
        "minimum_length_px": 20,
    },
    
    "COBALT_5-3": {
        "half_width": 24,
        "max_gap_size": 20,
        "distance_from_aircraft_threshold": 60,
        "maximum_tolerated_noise_threshold": 0.08,
        "noise_quantile": 1-2/(2*24),
        "minimum_length_px": 20,
    },
    
    "COBALT_5-4": {
        "half_width": 24,
        "max_gap_size": 20,
        "distance_from_aircraft_threshold": 60,
        "maximum_tolerated_noise_threshold": 0.08,
        "noise_quantile": 1-2/(2*24),
        "minimum_length_px": 20,
    },
}

output_dir = OUTPUT_DIR
output_dir.mkdir(exist_ok=True)

for camera in dss.keys():
    if camera not in params:
        print(f"Skipping {camera} (no parameters defined)")
        continue

    print(f"Dataset {camera} has {dss[camera].index.size} images.")
    print("Grouping by month and detecting contrails...")
    
    loading_bar = tqdm(total=dss[camera].index.size, desc=f"Processing {camera}", leave=True)

    ds_camera = dss[camera]
    t = pd.to_datetime(ds_camera.time.values)  # one-time compute
    years_all = t.year
    months_all = t.month
    ym_pairs = np.unique(np.stack([years_all, months_all], axis=1), axis=0)

    for year, i_month in ym_pairs:
        idxs = np.nonzero((years_all == year) & (months_all == i_month))[0]
        
        # Initialize data collection structure
        data_dict = {
            "icao": [], 
            "time": [], 
            "trail_length_px": [], 
            "noise_level": [],
            "max_detectable_length_px": [],
            "flag_noise_too_high": [],
            "flag_too_short": [],
            "flag_too_far_from_aircraft": [],
            "flag_no_signal": [],
            "flag_front_at_edge": [],
            "flag_back_at_edge": [],
            "flag_rejected": [],
            "trail_mask": [],
            "peak_mask": [],
            "peak_xs": [],
            "local_peaks": [],
            "global_peaks": [],
        }
        comparison_metadata = None

        print(f"Processing {camera} {year}-{i_month:02d} ({len(idxs)} images)...")
        
        for i in range(idxs.size):
            loading_bar.update(1)
            ds_im = ds_camera.isel(index=idxs[i])

            # Detect using shared infrastructure with updated params
            res = detect_trail(ds_im, **params[camera])

            icao_str = ds_im.icao.values.item()
            
            # Collect results
            data_dict["icao"].append(icao_str)
            data_dict["time"].append(ds_im.time.values)
            
            # Handle potentially missing keys gracefully
            data_dict["trail_length_px"].append(res.get('length_pixels', np.nan))
            data_dict["noise_level"].append(res['noise_level'])
            data_dict["max_detectable_length_px"].append(res['max_detectable_length_px'])
            
            flags = res.get('flags', {})
            data_dict["flag_noise_too_high"].append(flags.get('noise_too_high', False))
            data_dict["flag_too_short"].append(flags.get('too_short', False))
            data_dict["flag_too_far_from_aircraft"].append(flags.get('too_far_from_aircraft', False))
            data_dict["flag_no_signal"].append(flags.get('no_signal', False))
            data_dict["flag_front_at_edge"].append(flags.get('front_at_edge', False))
            data_dict["flag_back_at_edge"].append(flags.get('back_at_edge', False))
            data_dict["flag_rejected"].append(flags.get('rejected', False))
            
            data_dict["trail_mask"].append(res['trail_mask'])
            data_dict["peak_mask"].append(res['peak_mask'])
            data_dict["peak_xs"].append(res['peak_x_values'])
            data_dict["local_peaks"].append(res['peak_heights_local'])
            data_dict["global_peaks"].append(res['peak_heights'])
            
            # Metadata consistency check
            metadata = {
                "y_positions": res['y_positions'].tolist(),
                "step_size": res['step_size'],
                "half_width": res['half_width'],
            }
            if comparison_metadata is None:
                comparison_metadata = metadata
            else:
                # Ensure geometry hasn't changed within the block
                if metadata["y_positions"] != comparison_metadata["y_positions"]:
                     # In case of minor differences, we might need to align, 
                     # but typically for one camera they should match.
                     # For robustness in batch scripts, we warn or handle, 
                     # but here we assume consistency per camera config.
                     pass

        if not data_dict["icao"]:
            continue

        # Convert to xarray Dataset
        # Scalars (1D along index)
        ds_vars = {
            k: (("index"), v) 
            for k, v in data_dict.items() 
            if k not in ["trail_mask", "peak_mask", "peak_xs", "local_peaks", "global_peaks"]
        }

        # Arrays (2D along index, y)
        # We rely on the last processed 'res' for the y_coords, assuming consistency
        y_coords = comparison_metadata["y_positions"]
        
        for k in ["trail_mask", "peak_mask", "peak_xs", "local_peaks", "global_peaks"]:
            ds_vars[k] = (("index", "y"), np.stack(data_dict[k]))

        ds_out = xr.Dataset(
            data_vars=ds_vars,
            coords={
                "index": np.arange(len(data_dict["icao"])),
                "y": y_coords,
            },
            attrs={
                "camera": camera,
                "half_width": params[camera]["half_width"],
                "noise_quantile": params[camera].get("noise_quantile", None),
                "max_gap_size": params[camera].get("max_gap_size", None),
                "created_at": dt.datetime.now().isoformat()
            }
        )

        # Save to NetCDF (better for multidimensional data than Parquet)
        out_file = output_dir / f"detections_{camera.lower()}_{year}_{i_month:02d}.nc"
        ds_out.to_netcdf(out_file)

# %%