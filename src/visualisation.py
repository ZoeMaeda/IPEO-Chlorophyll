from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

EXTENT = [-21, -15.7, 14, 24]
PROJ = ccrs.PlateCarree()

CITIES = {
    "Dakhla":      (-15.93, 23.68),
    "Nouadhibou":  (-17.03, 20.93),
    "Nouakchott":  (-15.98, 18.09),
    "Saint-Louis": (-16.49, 16.02),
    "Dakar":       (-17.45, 14.69),
}


def style_map_axis(ax, show_left_labels=True):
    """Format a Cartopy map axis with Canary Current extent, coastlines, gridlines, and cities.

    Args:
        ax (cartopy.mpl.geoaxes.GeoAxes): Map axis to style in-place.
        show_left_labels (bool, optional): Whether to display latitude labels on the
            left edge. Defaults to True.
    """
    ax.set_extent(EXTENT, crs=PROJ)
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.85", zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6, zorder=3)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.5", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = show_left_labels

    for name, (lon, lat) in CITIES.items():
        ax.plot(lon, lat, marker="o", markersize=4, color="white",
                markeredgecolor="black", markeredgewidth=0.7,
                transform=PROJ, zorder=4)
        ax.text(lon + 0.15, lat, name, fontsize=6, va="center",
                transform=PROJ, zorder=4,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def plot_chl_sst_days(ds, days, save_path=None):
    """Plot side-by-side Chl-a (log scale) and SST maps for selected dates.

    Args:
        ds (xarray.Dataset): Dataset containing CHL, SST, latitude, and longitude.
        days (list[str]): Dates to plot (e.g., ["2018-07-01", "2018-07-02"]).
        save_path (str | Path, optional): Path to save the figure. If None, the
            figure is not saved. Defaults to None.

    Returns:
        tuple[matplotlib.figure.Figure, np.ndarray]: Created figure and array of map axes.
    """
    n = len(days)
    sst_days = [ds.SST.sel(time=d).squeeze() for d in days]
    svmin = min(float(a.min()) for a in sst_days)
    svmax = max(float(a.max()) for a in sst_days)

    fig, axes = plt.subplots(
        1, 2 * n, figsize=(4 * 2 * n, 6),
        subplot_kw={"projection": PROJ},
        constrained_layout=True,
    )

    labels = "abcdefghijklmnopqrstuvwxyz"
    for k, day in enumerate(days):
        m_chl = axes[k].pcolormesh(
            ds.longitude, ds.latitude, ds.CHL.sel(time=day).squeeze(),
            transform=PROJ, norm=LogNorm(vmin=0.05, vmax=20), cmap="viridis"
        )
        axes[k].set_title(f"{labels[k]}) Chl-a ({day})", fontsize=10)

        m_sst = axes[k + n].pcolormesh(
            ds.longitude, ds.latitude, ds.SST.sel(time=day).squeeze(),
            transform=PROJ, vmin=svmin, vmax=svmax, cmap="inferno"
        )
        axes[k + n].set_title(f"{labels[k + n]}) SST ({day})", fontsize=10)

    for i, ax in enumerate(axes):
        style_map_axis(ax, show_left_labels=(i == 0))

    fig.colorbar(m_chl, ax=axes[:n], shrink=0.7, pad=0.02, label="Chl-a [mg m$^{-3}$]")
    fig.colorbar(m_sst, ax=axes[n:], shrink=0.7, pad=0.02, label="SST [°C]")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, axes