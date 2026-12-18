import xarray as xr
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

DAYS = ["2012-12-15", "2012-12-16"]
EXTENT = [-21, -15.7, 14, 24]

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = xr.open_dataset(os.path.join(ROOT, "IPEO26_CHL_SST_4km.nc")) # ??

CITIES = {
    "Dakhla":      (-15.93, 23.68),
    "Nouadhibou":  (-17.03, 20.93),
    "Nouakchott":  (-15.98, 18.09),
    "Saint-Louis": (-16.49, 16.02),
    "Dakar":       (-17.45, 14.69),
}

# one SST scale across both days so they can be compared
sst_days = [ds.SST.sel(time=d).squeeze() for d in DAYS]
svmin = min(float(a.min()) for a in sst_days)
svmax = max(float(a.max()) for a in sst_days)

proj = ccrs.PlateCarree()
fig, axes = plt.subplots(1, 4, figsize=(16, 6),
                         subplot_kw={"projection": proj},
                         constrained_layout=True)

for k, day in enumerate(DAYS):
    m_chl = axes[k].pcolormesh(ds.longitude, ds.latitude,
                               ds.CHL.sel(time=day).squeeze(), transform=proj,
                               norm=LogNorm(vmin=0.05, vmax=20), cmap="viridis")
    axes[k].set_title(f"{'ab'[k]}) Chl-a ({day})", fontsize=10)

    m_sst = axes[k + 2].pcolormesh(ds.longitude, ds.latitude,
                                   ds.SST.sel(time=day).squeeze(), transform=proj,
                                   vmin=svmin, vmax=svmax, cmap="inferno")
    axes[k + 2].set_title(f"{'cd'[k]}) SST ({day})", fontsize=10)

for i, ax in enumerate(axes):
    ax.set_extent(EXTENT, crs=proj)
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.85", zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6, zorder=3)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = (i == 0)

    for name, (lon, lat) in CITIES.items():
        ax.plot(lon, lat, marker="o", markersize=4, color="white",
                markeredgecolor="black", markeredgewidth=0.7,
                transform=proj, zorder=4)
        ax.text(lon + 0.15, lat, name, fontsize=6, va="center",
                transform=proj, zorder=4,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])

fig.colorbar(m_chl, ax=axes[:2], shrink=0.7, pad=0.02,
             label="Chl-a  [mg m$^{-3}$]")
fig.colorbar(m_sst, ax=axes[2:], shrink=0.7, pad=0.02,
             label="SST  [°C]")

fig.savefig("CHLA_SST_CaboVerde.png", dpi=150, bbox_inches="tight")


import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature


def plot_test_reconstruction(original, masked, reconstruction,
                             longitude, latitude, day,
                             save_path="test_reconstruction.png"):

    EXTENT = [-21, -15.7, 14, 24]

    CITIES = {
        "Dakhla": (-15.93, 23.68),
        "Nouadhibou": (-17.03, 20.93),
        "Nouakchott": (-15.98, 18.09),
        "Saint-Louis": (-16.49, 16.02),
        "Dakar": (-17.45, 14.69),
    }

    proj = ccrs.PlateCarree()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 6),
        subplot_kw={"projection": proj},
        constrained_layout=True
    )

    images = [original, masked, reconstruction]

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

        ax.set_title(titles[i], fontsize=10)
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
        gl.left_labels = (i == 0)

        for name, (lon, lat) in CITIES.items():

            ax.plot(
                lon, lat,
                marker="o",
                markersize=4,
                color="white",
                markeredgecolor="black",
                transform=proj,
                zorder=4
            )

            ax.text(
                lon + 0.15, lat, name,
                fontsize=6,
                va="center",
                transform=proj,
                zorder=4,
                path_effects=[
                    pe.withStroke(linewidth=2, foreground="white")
                ]
            )

    fig.colorbar(
        im,
        ax=axes,
        shrink=0.7,
        pad=0.02,
        label="Chlorophyll-a [mg m$^{-3}$]"
    )

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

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
    