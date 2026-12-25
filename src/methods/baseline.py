import xarray as xr
import numpy as np
from scipy.interpolate import griddata

ocean_mask = ds.CHL.notnull().any(dim="time")
land_mask = ~ocean_mask

def perpixel_doy(ds):
    """Calulate results of Per-Pixel Day-of-Year Climatology.

    Args:
        ds (xarray.Dataset): Dataset containing CHL, SST, latitude, and longitude.
        
    Returns:
        xarray.Dataset: Dataset containing Per-Pixel Day-of-Year CHL, latitude, and longitude.
    """
    with xr.set_options(use_flox=False, use_numbagg=False):
        return 10**(np.log10(ds.CHL).where(ds.time.dt.year <2020).groupby(ds.time.dt.strftime("%m-%d")).mean("time",skipna= True))

def spatial_interpolation_one_day (ds, ocean_mask, method):  
    """Calulate CHL concentration with spatial intepolation.

    Args:
        ds (xarray.Dataset): Dataset containing CHL for latitude, and longitude for only one day.
        ocean_mask (array): mask of the ocean
        method (str): Method by which interpolation is calculated
        
    Returns:
        xarray.Dataset: Dataset containing spatial interpolation CHL with dimension latitude and longitude.
    """
    
    ds_log10 = np.log10(ds.where(ds != 0))
    lat = ds_log10['latitude'].values
    lon = ds_log10['longitude'].values
    LON, LAT = np.meshgrid(lon, lat)

    arr = ds_log10.values
    valid = np.isfinite(arr)
    target = ~valid & ocean_mask.values

    filled = arr.copy()

    if valid.sum()>=4 and target.any():
        points = np.column_stack([LON[valid], LAT[valid]])
        val = arr[valid]
        targets = np.column_stack([LON[target], LAT[target]])

        res = griddata(points,val,targets,method=method)
        
        nan = np.isnan(res)
        if np.isnan(res).any():
            res[nan] = griddata(points,val,targets[nan],method="nearest")
    

        filled[target]=res
    return ds_log10.copy(data=10**filled)


def spacial_interpolation (ds,  days=None, method="linear"):
    """Calulate CHL concentration with spatial intepolation for dates .

    Args:
        ds (xarray.Dataset): Dataset containing CHL, SST, latitude, and longitude.
        method (str): Method by which interpolation is calculated
        
    Returns:
        xarray.Dataset: Dataset containing spatial interpolation CHL with dimension latitude, longitude and time.
    """
    ocean_mask = ds.CHL.notnull().any(dim="time")
    
    if days is None:
        days = ds.time.values
    filled = [spatial_interpolation_one_day(ds.CHL.sel(time=day),ocean_mask,method) for day in days]

    return xr.concat(filled, dim="time").rename("CHL_interp")
    