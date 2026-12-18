from netCDF4 import num2date
import numpy as np
from scipy import ndimage

# # --- Extract parameters ---
# half_width = params[cam_name]["half_width_contrail_geolocation"]

# icao = ds_im.icao.values.item()
# date_str = ds_im.time.dt.strftime("%Y-%m-%d").values.item()
# camera = "srf02-01"


def fill_internal_gaps(trail_mask, max_gap_size):
    """
    Fills 1D gaps (sequences of False) that are up to
    'max_gap_size' long AND are 'internal' (surrounded by
    True values). It will not fill False blocks at the
    edges of the array.
    """
    # Make a copy to modify
    filled_mask = trail_mask.copy()

    # 1. Label all 'False' regions
    # 0 = True regions, 1, 2, 3... = each 'False' block
    label_array, num_features = ndimage.label(~filled_mask)

    # If no 'False' blocks, we're done
    if num_features == 0:
        return filled_mask

    # 2. Get the size of each labeled 'False' block
    # Note: region_sizes[0] is for 'True' pixels, so we ignore it.
    region_sizes = np.bincount(label_array.ravel(), minlength=num_features + 1)
    sizes_of_false_regions = region_sizes[1:]

    # 3. Get the labels (1, 2, 3...)
    all_labels = np.arange(1, num_features + 1)

    # 4. Find all labels that match our size criteria
    is_small_gap = (sizes_of_false_regions > 0) & (
        sizes_of_false_regions <= max_gap_size
    )
    small_gap_labels = all_labels[is_small_gap]

    if small_gap_labels.size == 0:
        return filled_mask

    # 5. --- THIS IS THE NEW LOGIC ---
    # Exclude any labels that are at the start or end of the array.
    labels_to_exclude = {label_array[0], label_array[-1]}
    labels_to_exclude.discard(0)  # Remove '0' if it was present

    if labels_to_exclude:
        # Use np.isin to find which of our 'small' labels
        # are *not* in the set of edge labels.
        is_internal_gap = ~np.isin(small_gap_labels, list(labels_to_exclude))
        final_labels_to_fill = small_gap_labels[is_internal_gap]
    else:
        # No edge gaps, so all small gaps are internal
        final_labels_to_fill = small_gap_labels
    # --- END NEW LOGIC ---

    if final_labels_to_fill.size == 0:
        return filled_mask

    # 6. Fill only the pixels belonging to the final, internal labels
    pixels_to_fill = np.isin(label_array, final_labels_to_fill)
    filled_mask[pixels_to_fill] = True

    return filled_mask


# import numpy as np
# import xarray as xr

# def fill_internal_gaps(mask, max_gap_size=1):
#     """Simple 1D binary closing to fill small gaps in the trail mask."""
#     # This is a basic implementation. If you have a specific util, swap this out.
#     from scipy.ndimage import binary_fill_holes
#     # Note: binary_fill_holes fills all bounded holes. 
#     # For strictly size-limited gaps, a simple convolution or iteration is safer.
#     # Here is a vectorized gap filler for 1D boolean arrays:
#     mask = mask.copy()
#     if max_gap_size < 1:
#         return mask
    
#     # Identify gaps
#     # A gap is 0 bounded by 1s.
#     # We can iterate for the size of gap
#     for _ in range(max_gap_size):
#         # Fill single pixel gaps: 1 0 1 -> 1 1 1
#         gap_mask = ~mask
#         shifted_left = np.concatenate([mask[1:], [False]])
#         shifted_right = np.concatenate([[False], mask[:-1]])
        
#         fillable = gap_mask & shifted_left & shifted_right
#         if not fillable.any():
#             break
#         mask[fillable] = True
#     return mask

def detect_trail(
    ds_im,
    half_width=5,
    minimum_length_px=12,
    sample_step=3,
    image_level_noise=True,
    distance_from_aircraft_threshold=20,
    maximum_tolerated_noise_threshold=0.05,
    noise_quantile=0.9,
    max_nans_crop_each_end=25,
    allowed_front_crop=3,
    max_gap_size=1,
    adjustment=(0.0, 0.0),
    x_offsets=None,
):
    intensity_channel = 1  # green channel
    pad = ds_im.sizes["x"] // 2
    neg_x_extension = ds_im.sizes["y"]-1 - 2 * pad
    y_positions = np.arange(neg_x_extension + pad, -pad, -sample_step)
    x_values = ds_im.x.values
    ds_im = ds_im.copy()

    if adjustment != (0.0, 0.0):
        x_adjustment, y_adjustment = adjustment
        ds_im = ds_im.pad({"y": (int(np.maximum(y_adjustment, 0)), int(np.maximum(-y_adjustment, 0)))}).roll(y=int(np.round(-y_adjustment)), roll_coords=False)
        ds_im = ds_im.pad({"x": (int(np.maximum(x_adjustment, 0)), int(np.maximum(-x_adjustment, 0)))}).roll(x=int(np.round(-x_adjustment)), roll_coords=False)
        ds_im = ds_im.where(ds_im.y.notnull(), drop=True)
        ds_im = ds_im.where(ds_im.x.notnull(), drop=True)

    if x_offsets is not None:
        x_offsets = np.nan_to_num(x_offsets, nan=0.0)
        x_offsets_sampled = np.interp(y_positions, np.arange(-pad, pad + neg_x_extension + 1, 1), x_offsets[::-1])
        x_values_adj = x_values.reshape(-1, 1) - x_offsets_sampled.reshape(1, -1)
        x_target_grid = np.arange(-pad, pad + 1, 1)
        output_im = np.empty((x_values_adj.shape[0], len(y_positions)))
        for y_idx, y_pos in enumerate(y_positions):
            known_im_vals = ds_im.isel(color=intensity_channel).image.sel(y=y_pos, method="nearest").values
            known_x_pos = x_values_adj[:, y_idx]
            output_im[:, y_idx] = np.interp(x_target_grid, known_x_pos, known_im_vals, left=np.nan, right=np.nan)
        x_values = x_target_grid.reshape(-1, 1).repeat(len(y_positions), axis=1)
    else:
        x_values = x_values.reshape(-1, 1).repeat(len(y_positions), axis=1)
        output_im = ds_im.isel(color=intensity_channel).image.sel(y=y_positions, method="nearest").values

    # --- Fitting Setup ---
    near_trail_mask = np.abs(x_values) <= half_width
    x_fit_points = x_values[~near_trail_mask].reshape(-1, len(y_positions))
    x_trail_mean = x_values[near_trail_mask].reshape(-1, len(y_positions)).mean(axis=0)

    M = np.vstack([x_fit_points[:, 0] ** 2, x_fit_points[:, 0], np.ones_like(x_fit_points[:, 0])]).T

    y_sample = output_im
    y_sample_outside_trail = y_sample[~near_trail_mask].reshape(-1, len(y_positions))
    y_sample_outside_trail = np.where(y_sample_outside_trail < 0.1, np.nan, y_sample_outside_trail)
    y_sample_near_trail = y_sample[near_trail_mask].reshape(-1, len(y_positions))

    # --- NEW: Calculate Max Detectable Length ---
    valid_y_slices = np.any(~np.isnan(y_sample_near_trail), axis=0)
    max_detectable_length_px = np.sum(valid_y_slices) * sample_step

    # --- Fit Execution ---
    n_nans = np.isnan(y_sample_outside_trail).sum(axis=1)
    top_nans, bottom_nans = 0, 0
    # (Simplified loop for brevity, same as previous logic)
    for i in range(y_sample_outside_trail.shape[0]):
        if n_nans[i] > 0 and top_nans <= max_nans_crop_each_end: top_nans += 1
        else: break
    for i in range(y_sample_outside_trail.shape[0] - 1, -1, -1):
        if n_nans[i] > 0 and bottom_nans <= max_nans_crop_each_end: bottom_nans += 1
        else: break

    crop_top = min(top_nans, max_nans_crop_each_end)
    crop_bottom = min(bottom_nans, max_nans_crop_each_end)
    y_sample_outside_trail = y_sample_outside_trail[crop_top : y_sample_outside_trail.shape[0] - crop_bottom, :]
    M = M[crop_top : M.shape[0] - crop_bottom, :]

    opt_param_sets, _, _, _ = np.linalg.lstsq(M, y_sample_outside_trail, rcond=None)

    in_trail_values = y_sample_near_trail.max(axis=0)
    x_max_indices = np.argmax(y_sample_near_trail, axis=0)
    x_max_values = x_max_indices + len(x_values) // 2 - half_width

    in_trail_expected = opt_param_sets[0] * x_trail_mean**2 + opt_param_sets[1] * x_trail_mean + opt_param_sets[2]
    near_trail_minimum = np.nanmedian(y_sample_near_trail, axis=0)

    peak_heights = in_trail_values - in_trail_expected
    peak_heights_local = in_trail_values - near_trail_minimum
    
    residuals = y_sample_outside_trail - (M @ opt_param_sets)
    noise_level = np.nanquantile(np.abs(residuals), noise_quantile, axis=None if image_level_noise else 0)

    if x_offsets is not None:
        x_trail_mean = x_trail_mean + x_offsets_sampled
        x_max_values = x_max_values + x_offsets_sampled

    # --- Flags Initialization ---
    flags = {
        "noise_too_high": False,
        "too_far_from_aircraft": False,
        "no_signal": False,  # Replaces implicit rejection. True if no peaks found.
        "too_short": False,
        "rejected": False,
        "end_at_edge": False,
    }
    rejection_reason = None 

    # 1. Noise Check
    if noise_level * 2 > maximum_tolerated_noise_threshold:
        flags["noise_too_high"] = True
        flags["rejected"] = True
        rejection_reason = "noise_too_high"
    
    # 2. Peak Masking
    peak_mask = peak_heights > 2 * noise_level
    local_peak_mask = peak_heights_local > 2 * noise_level
    trail_mask = peak_mask & local_peak_mask
    
    if trail_mask.any():
        x_front = x_max_values[trail_mask][np.argmin(y_positions[trail_mask])]
        for i in range(allowed_front_crop):
            if trail_mask.any() and np.abs(x_front - pad) == half_width:
                # see if we can crop some points at the start
                x_front = x_max_values[trail_mask][np.argmin(y_positions[trail_mask])]
                trail_mask[np.where(trail_mask)[0][np.argmin(y_positions[trail_mask])]] = False
        
    
    # Despeckling
    single_point_spikes = trail_mask[1:-1] & ~(trail_mask[:-2] | trail_mask[2:])
    trail_mask[1:-1][single_point_spikes] = False
    
    # NOTE: If mask is empty here, we haven't found a continuous segment
    if not trail_mask.any():
        flags["no_signal"] = True
        if not flags["rejected"]:
            flags["rejected"] = True
            rejection_reason = "no_signal"

    # Gap filling
    trail_mask = fill_internal_gaps(trail_mask, max_gap_size=max_gap_size)

    # 3. Connectivity Check (Only run if we have a signal so far)
    if trail_mask.any():
        iy_acft = np.argmin(np.abs(y_positions))
        
        # Identify start of segments
        indices = np.where(trail_mask & ~np.concatenate([trail_mask[1:], [False]]))[0]
        distances = np.abs(indices - iy_acft) * sample_step

        if np.min(distances) > distance_from_aircraft_threshold:
            flags["too_far_from_aircraft"] = True
            flags["rejected"] = True
            rejection_reason = "too_far_from_aircraft"
            trail_mask[:] = False
        else:
            closest_index = indices[np.argmin(distances)]
            
            # Isolate the segment connected to closest_index
            start_index = closest_index
            while start_index > 0 and trail_mask[start_index - 1]:
                start_index -= 1
            end_index = closest_index
            while end_index < len(trail_mask) - 1 and trail_mask[end_index + 1]:
                end_index += 1
            
            trail_mask[:start_index] = False
            trail_mask[end_index + 1 :] = False
            
            # Theoretical edge case: Segmentation somehow cleared the mask (unlikely)
            if not trail_mask.any():
                flags["no_signal"] = True
                flags["rejected"] = True
                rejection_reason = "segmentation_failed"

    # 4. Length Check
    length_px = 0
    if trail_mask.any():
        front_y = np.min(y_positions[trail_mask])
        back_y = np.max(y_positions[trail_mask])
        length_px = back_y - front_y
        
        
        if length_px < minimum_length_px:
            flags["too_short"] = True
            flags["rejected"] = True
            rejection_reason = "too_short"
            trail_mask[:] = False
            length_px = 0
    
    #  Edge Check
    if trail_mask.any():
        front_x = x_max_values[trail_mask][np.argmin(y_positions[trail_mask])]
        back_x = x_max_values[trail_mask][np.argmax(y_positions[trail_mask])]
        if np.abs(front_x - pad) == half_width:
            flags["front_at_edge"] = True
            flags["rejected"] = True
            rejection_reason = "peak_at_edge"
            trail_mask[:] = False
            length_px = 0
        if np.abs(back_x - pad) == half_width:
            flags["back_at_edge"] = True
            # flags["rejected"] = True
            # rejection_reason = "peak_at_edge"
            # trail_mask[:] = False
            # length_px = 0

    # 5. Position Adjustment
    adjustment_out = (0.0, 0.0)
    if trail_mask.any():
        detected_x_positions = x_max_values[trail_mask] - len(x_values) // 2
        detected_y_positions = y_positions[trail_mask]
        contrail_front_y = np.min(detected_y_positions)
        contrail_front_x = detected_x_positions[np.argmin(detected_y_positions)]
        adjustment_out = (contrail_front_x, -contrail_front_y)

    return {
        "trail_mask": trail_mask,
        "peak_mask": peak_mask,
        "peak_heights": peak_heights,
        "peak_heights_local": peak_heights_local,
        "noise_level": noise_level,
        "fit_parameters": opt_param_sets,
        "y_positions": y_positions,
        "x_trail_mean": x_trail_mean,
        "peak_x_values": x_max_values,
        "half_width": half_width,
        "rejection_reason": rejection_reason,
        "flags": flags,
        "step_size": sample_step,
        "length_pixels": int(length_px),
        "max_detectable_length_px": int(max_detectable_length_px),
        "position_adjustment_px": adjustment_out,
    }

# def detect_trail(
#     ds_im,
#     half_width=5,
#     minimum_length_px=12,
#     sample_step=3,
#     image_level_noise=True,
#     distance_from_aircraft_threshold=20,
#     maximum_tolerated_noise_threshold=0.05,
#     max_nans_crop_each_end=25,
#     max_gap_size=1,
#     adjustment=(0.0, 0.0),
#     x_offsets=None,  # optional array of x offsets for each y position
# ):
#     pad = ds_im.sizes["x"] // 2
#     neg_x_extension = ds_im.sizes["y"] - 2 * pad

#     y_positions = np.arange(neg_x_extension + pad, -pad, -sample_step)
#     x_values = ds_im.x.values
#     ds_im = ds_im.copy()

#     if adjustment != (0.0, 0.0):
#         x_adjustment, y_adjustment = adjustment
#         # pad and shift ds_im.image accordingly
#         ds_im = ds_im.pad(
#             {
#                 "y": (
#                     int(np.maximum(y_adjustment, 0)),
#                     int(np.maximum(-y_adjustment, 0)),
#                 ),
#             }
#         ).roll(y=int(np.round(-y_adjustment)), roll_coords=False)
#         ds_im = ds_im.pad(
#             {
#                 "x": (
#                     int(np.maximum(x_adjustment, 0)),
#                     int(np.maximum(-x_adjustment, 0)),
#                 ),
#             }
#         ).roll(x=int(np.round(-x_adjustment)), roll_coords=False)
#         # drop columns with na indexes
#         ds_im = ds_im.where(ds_im.y.notnull(), drop=True)
#         ds_im = ds_im.where(ds_im.x.notnull(), drop=True)

#     if x_offsets is not None:
#         # make x_values a function of y.
#         x_offsets = np.nan_to_num(x_offsets, nan=0.0)
#         x_offsets_sampled = np.interp(
#             y_positions, np.arange(-pad, pad + neg_x_extension + 1, 1), x_offsets[::-1]
#         )
#         x_values_adj = x_values.reshape(-1, 1) - x_offsets_sampled.reshape(1, -1)
#         # x_values = x_values_adj

#         x_target_grid = np.arange(-pad, pad + 1, 1)
#         output_im = np.empty((x_values_adj.shape[0], len(y_positions)))

#         for y_idx, y_pos in enumerate(y_positions):
#             known_im_vals = (
#                 # ds_im.image.sel(color=0).sel(y=y_pos, method="nearest").values
#                 ((ds_im.image**2).sum("color")**0.5).sel(y=y_pos, method="nearest").values
#             )
#             known_x_pos = x_values_adj[:, y_idx]
#             output_im[:, y_idx] = np.interp(
#                 x_target_grid, known_x_pos, known_im_vals, left=np.nan, right=np.nan
#             )

#         x_values = x_target_grid.reshape(-1, 1).repeat(len(y_positions), axis=1)

#     else:
#         x_values = x_values.reshape(-1, 1).repeat(len(y_positions), axis=1)
#         # output_im = ds_im.image.sel(color=0).sel(y=y_positions, method="nearest").values
#         output_im = ((ds_im.image**2).sum("color")**0.5).sel(y=y_positions, method="nearest").values

#     near_trail_mask = np.abs(x_values) <= half_width
#     x_fit_points = x_values[~near_trail_mask].reshape(-1, len(y_positions))
#     x_trail_mean = x_values[near_trail_mask].reshape(-1, len(y_positions)).mean(axis=0)

#     rejection_reason = None

#     # We are solving M * p = y, where p = [a, b, c]
#     # M will have columns [x^2, x, 1]
#     M = np.vstack(
#         [x_fit_points[:, 0] ** 2, x_fit_points[:, 0], np.ones_like(x_fit_points[:, 0])]
#     ).T

#     y_sample = output_im
#     y_sample_outside_trail = y_sample[~near_trail_mask].reshape(-1, len(y_positions))
#     y_sample_outside_trail = np.where(y_sample_outside_trail < 0.1, np.nan, y_sample_outside_trail)
#     y_sample_near_trail = y_sample[near_trail_mask].reshape(-1, len(y_positions))

#     # need to crop y_sample_near trail so that nans are less of a problem.
#     # crop up to 10 px from each end
#     n_nans = np.isnan(y_sample_outside_trail).sum(axis=1)
#     # work out how many rows at the top or bottom have nans
#     top_nans = 0
#     for i in range(y_sample_outside_trail.shape[0]):
#         if n_nans[i] > 0 and top_nans <= max_nans_crop_each_end:
#             top_nans += 1
#         else:
#             break
#     bottom_nans = 0
#     for i in range(y_sample_outside_trail.shape[0] - 1, -1, -1):
#         if n_nans[i] > 0 and bottom_nans <= max_nans_crop_each_end:
#             bottom_nans += 1
#         else:
#             break

#     crop_top = min(top_nans, max_nans_crop_each_end)
#     crop_bottom = min(bottom_nans, max_nans_crop_each_end)
#     y_sample_outside_trail = y_sample_outside_trail[
#         crop_top : y_sample_outside_trail.shape[0] - crop_bottom, :
#     ]
#     M = M[crop_top : M.shape[0] - crop_bottom, :]

#     opt_param_sets, _, _, _ = np.linalg.lstsq(M, y_sample_outside_trail, rcond=None)
#     # opt_param_sets shape is (3, n_samples)

#     in_trail_values = y_sample_near_trail.max(axis=0)
#     x_max_indices = np.argmax(y_sample_near_trail, axis=0)
#     x_max_values = x_max_indices + len(x_values) // 2 - half_width  # [0 - 110]

#     in_trail_expected = (
#         opt_param_sets[0] * x_trail_mean**2
#         + opt_param_sets[1] * x_trail_mean
#         + opt_param_sets[2]
#     )
#     # near_trail_minimum = y_sample_near_trail.min(axis=0)
#     near_trail_minimum = np.nanmedian(y_sample_near_trail, axis=0)

#     peak_heights = in_trail_values - in_trail_expected
#     peak_heights_local = in_trail_values - near_trail_minimum

#     residuals = y_sample_outside_trail - (M @ opt_param_sets)
#     noise_level = np.nanquantile(
#         np.abs(residuals), 0.9, axis=None if image_level_noise else 0
#     )

#     if x_offsets is not None:
#         x_trail_mean = x_trail_mean + x_offsets_sampled
#         x_max_values = x_max_values + x_offsets_sampled

#     if noise_level * 2 > maximum_tolerated_noise_threshold:
#         rejection_reason = "noise_too_high"
#         return {
#             "trail_mask": np.zeros_like(y_positions, dtype=bool),
#             "peak_heights": peak_heights,
#             "peak_heights_local": peak_heights_local,
#             "noise_level": noise_level,
#             "fit_parameters": opt_param_sets,
#             "y_positions": y_positions,
#             "x_trail_mean": x_trail_mean,
#             "peak_x_values": x_max_values,
#             "half_width": half_width,
#             "rejection_reason": rejection_reason,
#         }

#     peak_mask = peak_heights > 2 * noise_level
#     local_peak_mask = peak_heights_local > 2 * noise_level

#     trail_mask = peak_mask & local_peak_mask  # 1-D boolean array
#     # identify single point spikes and remove them
#     single_point_spikes = trail_mask[1:-1] & ~(trail_mask[:-2] | trail_mask[2:])
#     trail_mask[1:-1][single_point_spikes] = False

#     # idenitfy small gaps and fill them
#     # small_gaps = ~trail_mask[1:-1] & (trail_mask[:-2] & trail_mask[2:])
#     # trail_mask[1:-1][small_gaps] = True
#     trail_mask = fill_internal_gaps(trail_mask, max_gap_size=max_gap_size)

#     # look for a single continuous segment of the trail mask, beginning near the aircraft position
#     if trail_mask.any():
#         iy_acft = np.argmin(np.abs(y_positions))
#         # indices = np.where(trail_mask & ~np.concatenate([trail_mask[:-1], [False]]))[0]
#         # the above is intended to find the *start* of each continuous segment (i.e. higher index in y_positions)
#         # but it fails if the trail starts at the first index. Use this instead:
#         indices = np.where(trail_mask & ~np.concatenate([trail_mask[1:], [False]]))[0]
#         distances = np.abs(indices - iy_acft) * sample_step

#         if np.min(distances) > distance_from_aircraft_threshold:
#             # trail is too far from aircraft position, likely a false positive
#             trail_mask[:] = False
#             rejection_reason = "too_far_from_aircraft"
#         else:
#             closest_index = indices[np.argmin(distances)]

#             # expand from closest_index until the trail_mask is False
#             start_index = closest_index
#             while start_index > 0 and trail_mask[start_index - 1]:
#                 start_index -= 1

#             end_index = closest_index
#             while end_index < len(trail_mask) - 1 and trail_mask[end_index + 1]:
#                 end_index += 1

#             # zero out everything outside start_index to end_index
#             trail_mask[:start_index] = False
#             trail_mask[end_index + 1 :] = False

#             if not trail_mask.any():
#                 rejection_reason = "no_continuous_segment"

#     if trail_mask.any():
#         front_y = np.min(y_positions[trail_mask])
#         back_y = np.max(y_positions[trail_mask])
#         length_px = back_y - front_y
#         if length_px < minimum_length_px:
#             trail_mask[:] = False
#             rejection_reason = "too_short"

#     # build a return dictionary
#     # contail the mask, peak heights, noise level, fit parameters

#     if trail_mask.any():
#         # work out position adjustment
#         detected_x_positions = x_max_values[trail_mask] - len(x_values) // 2
#         detected_y_positions = y_positions[trail_mask]

#         contrail_front_y = np.min(detected_y_positions)
#         contrail_front_x = detected_x_positions[np.argmin(detected_y_positions)]
#         adjustment = (contrail_front_x, -contrail_front_y)

#     result = {
#         "trail_mask": trail_mask,
#         "peak_heights": peak_heights,
#         "peak_heights_local": peak_heights_local,
#         "noise_level": noise_level,
#         "fit_parameters": opt_param_sets,
#         "y_positions": y_positions,
#         "x_trail_mean": x_trail_mean,
#         "peak_x_values": x_max_values,
#         "half_width": half_width,
#         "rejection_reason": rejection_reason,
#         "step_size": sample_step,
#         "length_pixels": int(back_y - front_y) if trail_mask.any() else 0,
#         "position_adjustment_px": adjustment if trail_mask.any() else (0.0, 0.0),
#     }
#     return result
