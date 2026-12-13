import xarray as xr

def perpixel_doy (ds):
    """Calulate results of Per-Pixel Day-of-Year Climatology.

    Args:
        ds (xarray.Dataset): Dataset containing CHL, SST, latitude, and longitude.
        
    Returns:
        xarray.Dataset: Dataset containing Per-Pixel Day-of-Year CHL, latitude, and longitude.
    """
    return ds.CHL.groupby("time.day_of_year").mean("time",skipna= True)
    