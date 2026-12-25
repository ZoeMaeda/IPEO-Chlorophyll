
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ============================================================
# GENERAL SETTINGS
# ============================================================

EXTENT = [-21, -15.7, 14, 24]
PROJ = ccrs.PlateCarree()

CITIES = {
    "Dakhla": (-15.93, 23.68),
    "Nouadhibou": (-17.03, 20.93),
    "Nouakchott": (-15.98, 18.09),
    "Saint-Louis": (-16.49, 16.02),
    "Dakar": (-17.45, 14.69),
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "IPEO26_CHL_SST_4km.nc")


# ============================================================
# MAP STYLING
# ============================================================

def style_map_axis(ax, show_left_labels=True):
    """
    Apply a common style to a Cartopy map axis.

    Parameters
    ----------
    ax : matplotlib axis
        Cartopy map axis.
    show_left_labels : bool
        Whether to display latitude labels on the left.
    """

    proj = ccrs.PlateCarree()

    ax.set_extent(EXTENT, crs=proj)

    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor="0.85",
        zorder=2
    )

    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"),
        linewidth=0.6,
        zorder=3
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.3,
        color="0.5",
        alpha=0.5
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = show_left_labels

    for name, (lon, lat) in CITIES.items():

        ax.plot(
            lon,
            lat,
            marker="o",
            markersize=4,
            color="white",
            markeredgecolor="black",
            markeredgewidth=0.7,
            transform=proj,
            zorder=4
        )

        ax.text(
            lon + 0.15,
            lat,
            name,
            fontsize=6,
            va="center",
            transform=proj,
            zorder=4,
            path_effects=[
                pe.withStroke(linewidth=2, foreground="white")
            ]
        )


# ============================================================
# CHLOROPHYLL AND SST VISUALIZATION
# ============================================================

def plot_chl_sst_days(ds, days, save_path=None):
    """
    Plot chlorophyll-a and SST maps for selected days.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing CHL and SST.
    days : list
        Dates to visualize.
    save_path : str, optional
        Path to save the figure.
    """

    n_days = len(days)

    if n_days == 0:
        raise ValueError("At least one day must be provided.")

    # SST scale shared across all selected days
    sst_days = [
        ds.SST.sel(time=day).squeeze()
        for day in days
    ]

    svmin = min(float(a.min()) for a in sst_days)
    svmax = max(float(a.max()) for a in sst_days)

    proj = ccrs.PlateCarree()

    fig, axes = plt.subplots(
        2,
        n_days,
        figsize=(5 * n_days, 10),
        subplot_kw={"projection": proj},
        constrained_layout=True,
        squeeze=False
    )

    for k, day in enumerate(days):

        # Chlorophyll-a
        m_chl = axes[0, k].pcolormesh(
            ds.longitude,
            ds.latitude,
            ds.CHL.sel(time=day).squeeze(),
            transform=proj,
            norm=LogNorm(vmin=0.05, vmax=20),
            cmap="viridis"
        )

        axes[0, k].set_title(
            f"Chl-a ({day})",
            fontsize=10
        )

        # SST
        m_sst = axes[1, k].pcolormesh(
            ds.longitude,
            ds.latitude,
            sst_days[k],
            transform=proj,
            vmin=svmin,
            vmax=svmax,
            cmap="inferno"
        )

        axes[1, k].set_title(
            f"SST ({day})",
            fontsize=10
        )

        # Common map styling
        style_map_axis(
            axes[0, k],
            show_left_labels=(k == 0)
        )

        style_map_axis(
            axes[1, k],
            show_left_labels=(k == 0)
        )

    # Chlorophyll colorbar
    fig.colorbar(
        m_chl,
        ax=axes[0, :].tolist(),
        shrink=0.7,
        pad=0.02,
        label="Chl-a [mg m$^{-3}$]"
    )

    # SST colorbar
    fig.colorbar(
        m_sst,
        ax=axes[1, :].tolist(),
        shrink=0.7,
        pad=0.02,
        label="SST [°C]"
    )

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=150,
            bbox_inches="tight"
        )

    plt.show()


# ============================================================
# U-NET RECONSTRUCTION VISUALIZATION
# ============================================================

def plot_test_reconstruction(
    original,
    masked,
    reconstruction,
    longitude,
    latitude,
    day,
    save_path="test_reconstruction.png"
):
    """
    Compare original CHL, masked CHL and U-Net reconstruction.

    Parameters
    ----------
    original : numpy.ndarray
        Original CHL map (mg/m3).
    masked : numpy.ndarray
        CHL map with hidden pixels removed.
    reconstruction : numpy.ndarray
        Reconstructed CHL map (mg/m3).
    longitude : numpy.ndarray
        Longitude coordinates.
    latitude : numpy.ndarray
        Latitude coordinates.
    day : str
        Date or description of the image.
    save_path : str
        Output figure path.
    """

    proj = ccrs.PlateCarree()

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 6),
        subplot_kw={"projection": proj},
        constrained_layout=True
    )

    images = [
        original,
        masked,
        reconstruction
    ]

    titles = [
        f"a) Original CHL ({day})",
        "b) Masked CHL",
        "c) U-Net Reconstruction"
    ]

    for i, ax in enumerate(axes):

        im = ax.pcolormesh(
            longitude,
            latitude,
            images[i],
            transform=proj,
            norm=LogNorm(vmin=0.05, vmax=20),
            cmap="viridis"
        )

        ax.set_title(
            titles[i],
            fontsize=10
        )

        style_map_axis(
            ax,
            show_left_labels=(i == 0)
        )

    # Shared colorbar
    fig.colorbar(
        im,
        ax=axes,
        shrink=0.7,
        pad=0.02,
        label="Chlorophyll-a [mg m$^{-3}$]"
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

# ============================================================
# PER-PIXEL DAY-OF-YEAR CLIMATOLOGY VISUALIZATION
# ============================================================

def plot_chl_pp_doy(ds, dates, save_path=None):
    """Plot Per-Pixel Day_of_year climatology maps for selected dates.

    Args:
        ds (xarray.Dataset): Dataset containing Per-pixel day of year average of CHL, latitude, and longitude.
        dates (list[str]): Dates to plot(e.g., ["2018-07-01", "2018-07-02"]).
        save_path (str | Path, optional): Path to save the figure. If None, the
            figure is not saved. Defaults to None.

    Returns:
        tuple[matplotlib.figure.Figure, np.ndarray]: Created figure and array of map axes.
    """
    n = len(dates) #number of days
    doys = [int(datetime.strptime(date,"%Y-%m-%d").strftime('%j')) for date in dates]
    CHL_days = [ds.isel(day_of_year=d).squeeze() for d in doys]

    fig, axes = plt.subplots(
        1, n, figsize=(4 * n, 6),
        subplot_kw={"projection": PROJ},
        constrained_layout=True,
    )

    labels = "abcdefghijklmnopqrstuvwxyz"
    for k, d in enumerate(doys):
        m_chl = axes[k].pcolormesh(
            ds.longitude, ds.latitude, ds.isel(day_of_year=d).squeeze(),
            transform=PROJ, norm=LogNorm(vmin=0.05, vmax=20), cmap="viridis"
        )
        axes[k].set_title(f"{labels[k]}) Chl-a ({d})", fontsize=10)

    for i, ax in enumerate(axes):
        ax.set_extent(EXTENT, crs=PROJ)
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.85", zorder=2)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6, zorder=3)

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = (i == 0)

        for name, (lon, lat) in CITIES.items():
            ax.plot(lon, lat, marker="o", markersize=4, color="white",
                    markeredgecolor="black", markeredgewidth=0.7,
                    transform=PROJ, zorder=4)
            ax.text(lon + 0.15, lat, name, fontsize=6, va="center",
                    transform=PROJ, zorder=4,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    fig.colorbar(m_chl, ax=axes[:n], shrink=0.7, pad=0.02, label="Chl-a [mg m$^{-3}$]")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, axes

# ============================================================
# SPATIAL INTERPRETATION VISUALIZATION
# ============================================================
    
def plot_chl_spatial_interp(ds, dates, save_path=None):
    """Plot spatial interpolation maps for selected dates.

    Args:
        ds (xarray.Dataset): Dataset containing interpolated CHL, latitude and longitude.
        dates (list[str]): Dates to plot(e.g., ["2018-07-01", "2018-07-02"]).
        save_path (str | Path, optional): Path to save the figure. If None, the
            figure is not saved. Defaults to None.

    Returns:
        tuple[matplotlib.figure.Figure, np.ndarray]: Created figure and array of map axes.
    """
    n = len(dates) #number of days
    fig, axes = plt.subplots(
        1, n, figsize=(4 * n, 6),
        subplot_kw={"projection": PROJ},
        constrained_layout=True,
        squeeze = False,
    )
    axes=axes.ravel()

    labels = "abcdefghijklmnopqrstuvwxyz"
    for k, d in enumerate(dates):
        m_chl = axes[k].pcolormesh(
            ds.longitude, ds.latitude, ds.sel(time=d).squeeze(),
            transform=PROJ, norm=LogNorm(vmin=0.05, vmax=20), cmap="viridis"
        )
        axes[k].set_title(f"{labels[k]}) Chl-a ({d})", fontsize=10)

    for i, ax in enumerate(axes):
        ax.set_extent(EXTENT, crs=PROJ)
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.85", zorder=2)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6, zorder=3)

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.5)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = (i == 0)

        for name, (lon, lat) in CITIES.items():
            ax.plot(lon, lat, marker="o", markersize=4, color="white",
                    markeredgecolor="black", markeredgewidth=0.7,
                    transform=PROJ, zorder=4)
            ax.text(lon + 0.15, lat, name, fontsize=6, va="center",
                    transform=PROJ, zorder=4,
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    fig.colorbar(m_chl, ax=axes[:n], shrink=0.7, pad=0.02, label="Chl-a [mg m$^{-3}$]")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, axes
    


import numpy as np


def visualise_test_sample(
    idx,
    results,
    test_dataset,
    stats,
    longitude,
    latitude,
    input_setup="chl_sst",
    day=None,
    save_path=None
):

    prediction = results["predictions"][idx, 0].numpy()
    target = results["targets"][idx, 0].numpy()
    loss_mask = results["masks"][idx, 0].numpy().astype(bool)

    test_sample = test_dataset[idx]

    # Recover the original CHL validity mask
    if input_setup in ["chl_sst", "chl"]:
        input_mask = test_sample["X"][7].numpy() > 0.5
        original_mask = input_mask | loss_mask

    elif input_setup == "sst":
        # SST-only model does not receive a CHL input mask
        original_mask = loss_mask

    else:
        raise ValueError("Unknown input_setup")

    # Inverse standardisation and log transformation
    chl_mean = stats["chl_mean"]
    chl_std = stats["chl_std"]

    original_chl = 10 ** (target * chl_std + chl_mean)
    predicted_chl = 10 ** (prediction * chl_std + chl_mean)

    # Original observations
    original_map = original_chl.copy()
    original_map[~original_mask] = np.nan

    # Reconstructed map
    full_reconstruction = original_chl.copy()
    full_reconstruction[~original_mask] = predicted_chl[~original_mask]

    # Available CHL observations after artificial masking
    if input_setup in ["chl_sst", "chl"]:
        masked_map = original_chl.copy()
        masked_map[~input_mask] = np.nan
    else:
        # No CHL observations are provided to the SST-only model
        masked_map = np.full_like(original_chl, np.nan)

    plot_test_reconstruction(
        original=original_map,
        masked=masked_map,
        reconstruction=full_reconstruction,
        longitude=longitude,
        latitude=latitude,
        day=day or f"Test sample {idx}",
        save_path=save_path
    )