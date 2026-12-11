import numpy as np
import xarray as xr


def transform_data(ds):
    
    ds = ds.copy()

    # CHL: mg m-3 -> log10(CHL)
    chl = ds.CHL.values.astype(np.float32)
    chl_log = np.full(chl.shape, np.nan, dtype=np.float32)

    valid = ds.CHL_mask.values & np.isfinite(chl) & (chl > 0)
    chl_log[valid] = np.log10(chl[valid])

    ds["CHL"] = (ds.CHL.dims, chl_log)

    # SST: Kelvin to Celsius
    sst = ds.SST.values.astype(np.float32)
    sst -= np.float32(273.15)
    ds["SST"] = (ds.SST.dims, sst)

    return ds


def split_by_year(ds):
    
    ds_train = ds.sel(time=slice("2010-01-01", "2018-12-31"))
    ds_val = ds.sel(time=slice("2019-01-01", "2019-12-31"))
    ds_test = ds.sel(time=slice("2020-01-01", "2020-12-31"))

    return ds_train, ds_val, ds_test


def train_stats(ds_train):
    
    chl = ds_train.CHL.values
    sst = ds_train.SST.values

    stats = {"chl_mean": float(np.nanmean(chl)),
        "chl_std": float(np.nanstd(chl)),
        "sst_mean": float(np.nanmean(sst)),
        "sst_std": float(np.nanstd(sst)),}

    if stats["chl_std"] == 0 or stats["sst_std"] == 0:
        raise ValueError("Standard deviation cannot be zero")

    return stats


def standardisation(ds_split, stats):
    
    chl = ds_split.CHL.values.astype(np.float32, copy=True)
    sst = ds_split.SST.values.astype(np.float32, copy=True)

    chl = (chl - stats["chl_mean"]) / stats["chl_std"]
    sst = (sst - stats["sst_mean"]) / stats["sst_std"]

    return {"chl": chl,
        "sst": sst,
        "mask": ds_split.CHL_mask.values.astype(bool),
        "time": ds_split.time.values,}


def fill_nans(split_data, fill_value=0.0):
    
    split_data["chl"] = np.nan_to_num(split_data["chl"], nan=fill_value)

    split_data["sst"] = np.nan_to_num(split_data["sst"], nan=fill_value)

    return split_data




def get_valid_indices(data, k=3):
    
    n_days = len(data["time"])

    if n_days <= 2 * k:
        raise ValueError("Not enough days for the selected temporal window")

    # Exclude days at the boundaries
    candidate_indices = np.arange(k, n_days - k)

    # Keep only days with at least one valid CHL pixel
    valid_indices = [i for i in candidate_indices if data["mask"][i].sum() > 0]

    return np.array(valid_indices, dtype=int)


def artificial_masking(chl_target, original_mask, donor_mask):
    
    if chl_target.shape != original_mask.shape:
        raise ValueError("CHL target and original mask must have the same shape")

    if chl_target.shape != donor_mask.shape:
        raise ValueError("CHL target and donor mask must have the same shape")

    original_mask = original_mask.astype(bool)
    donor_mask = donor_mask.astype(bool)

    # Pixels available to the model
    input_mask = original_mask & donor_mask

    # Pixels hidden artificially but with a known reference value
    loss_mask = original_mask & ~donor_mask

    # Copy the original image and hide unavailable pixels
    chl_input = chl_target.copy()
    chl_input[~input_mask] = 0.0

    return {"chl_input": chl_input,
        "input_mask": input_mask,
        "target": chl_target.copy(),
        "loss_mask": loss_mask,}


def get_valid_pairs(data,all_time,all_masks, k=3,min_percentage=5,random_seed=42):
    
    rng = np.random.default_rng(random_seed)

    if len(all_time) != len(all_masks):
        raise ValueError("all_time and all_masks must have the same length")

    valid_indices = get_valid_indices(data, k=k)

    split_dates = set(
        np.asarray(data["time"]).astype("datetime64[D]")
    )

    all_dates = np.asarray(all_time).astype("datetime64[D]")

    # Donors must belong to the current dataset split
    allowed_donor_indices = [i for i, date in enumerate(all_dates) if date in split_dates]

    pairs = []

    for target_index in valid_indices:

        target_date = np.datetime64(data["time"][target_index], "D")

        target_year = int(str(target_date)[:4])
        target_month = int(str(target_date)[5:7])

        original_mask = data["mask"][target_index].astype(bool)
        valid_pixels = np.sum(original_mask)

        if valid_pixels == 0:
            continue

        # Exclude all dates within the temporal window
        window_start = target_date - np.timedelta64(k, "D")
        window_end = target_date + np.timedelta64(k, "D")

        same_month_candidates = [
            i for i in allowed_donor_indices
            if (int(str(all_dates[i])[5:7]) == target_month and not (window_start <= all_dates[i] <= window_end))]

        # Priority 1: following year
        next_year_candidates = [i for i in same_month_candidates if int(str(all_dates[i])[:4]) == target_year + 1]

        # Priority 2: previous year
        previous_year_candidates = [i for i in same_month_candidates if int(str(all_dates[i])[:4]) == target_year - 1]

        # Priority 3: other dates in the same month and split
        other_candidates = [i for i in same_month_candidates if (i not in next_year_candidates and i not in previous_year_candidates)]

        candidate_groups = [next_year_candidates, previous_year_candidates, other_candidates]

        donor_found = False

        for candidates in candidate_groups:

            candidates = candidates.copy()
            rng.shuffle(candidates)

            for donor_index in candidates:

                donor_mask = all_masks[donor_index].astype(bool)

                input_percentage = (np.sum(original_mask & donor_mask)/ valid_pixels * 100)

                loss_percentage = (np.sum(original_mask & ~donor_mask)/ valid_pixels * 100)

                if (input_percentage >= min_percentage and loss_percentage >= min_percentage):
                    pairs.append((target_index, donor_index))
                    donor_found = True
                    break

            if donor_found:
                break

    return pairs
