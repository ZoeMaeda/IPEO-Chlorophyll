import numpy as np


def split_by_year(ds):
    """Split Dataset into train (2010–2018), val (2019), and test (2020).

    Args:
        ds (xr.Dataset): Full dataset containing CHL and SST variables.

    Returns:
        tuple[xr.Dataset, xr.Dataset, xr.Dataset]: Training, validation, and test datasets.
    """
    ds_train = ds.sel(time=slice("2010-01-01", "2018-12-31"))
    ds_val   = ds.sel(time=slice("2019-01-01", "2019-12-31"))
    ds_test  = ds.sel(time=slice("2020-01-01", "2020-12-31"))
    return ds_train, ds_val, ds_test


def train_stats(ds_train):
    """Compute mean and standard deviation for log10(CHL) and SST on the training set.

    Args:
        ds_train (xr.Dataset): Training split with CHL already in log10.

    Returns:
        dict[str, float]: Dictionary with 'chl_mean', 'chl_std', 'sst_mean', 'sst_std'.
    """
    chl = ds_train.CHL.values
    sst = ds_train.SST.values

    return {
        "chl_mean": float(np.nanmean(chl)),
        "chl_std":  float(np.nanstd(chl)),
        "sst_mean": float(np.nanmean(sst)),
        "sst_std":  float(np.nanstd(sst)),
    }


def standardisation(ds_split, stats):
    """Standardise CHL and SST using training-set statistics.

    Args:
        ds_split (xr.Dataset): Dataset split with CHL (in log10), SST, CHL_mask, and time.
        stats (dict[str, float]): Training-set mean and std for CHL and SST.

    Returns:
        dict[str, np.ndarray]: Standardised arrays ('chl', 'sst') with NaNs preserved,
            plus the CHL validity mask ('mask') and timestamps ('time').
    """
    chl = ds_split.CHL.values.astype(np.float32, copy=True)
    sst = ds_split.SST.values.astype(np.float32, copy=True)

    chl -= np.float32(stats["chl_mean"])
    chl /= np.float32(stats["chl_std"])
    sst -= np.float32(stats["sst_mean"])
    sst /= np.float32(stats["sst_std"])

    return {
    "chl": chl,
    "sst": sst,
    "mask": ds_split.CHL_mask.values,
    "time": ds_split.time.values,
}


def fill_nans(split_data, fill_value=0.0):
    """Replace NaNs in CHL and SST with a value.

    Args:
        split_data (dict[str, np.ndarray]): Output dictionary from standardisation.
        fill_value (float, optional): Value used to replace NaNs. Defaults to 0.0.

    Returns:
        dict[str, np.ndarray]: Updated dictionary with NaNs replaced in 'chl' and 'sst'.
    """
    np.nan_to_num(split_data["chl"], copy=False, nan=fill_value)
    np.nan_to_num(split_data["sst"], copy=False, nan=fill_value)
    
    return split_data