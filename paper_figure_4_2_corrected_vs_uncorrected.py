"""
paper_figure_4_2_corrected_vs_uncorrected.py

Publication figure for Section 4.2: spatial pattern of the difference between
bias-corrected and uncorrected wind speed exceedance days, using the
daily-maximum multi-model mean (25 mph threshold, 50th percentile), for the
historical baseline (1994-2014) and all three emissions scenarios (2050).

Four-panel CONUS map (2x2): (a) historical, (b) ssp245, (c) ssp370,
(d) ssp585, sharing one color scale so magnitude is directly comparable
across time periods/scenarios.

The historical panel is sourced from the ssp370 multi-model-mean files, same
convention as Fig. 5's historical row (see paper_figure_4_3_max_vs_avg.py) --
added per Chris/Mark's review comment on Fig. 5, extended to Fig. 4, 2026-08-27.
"""

import os
import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.geometry import Point
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

EXPERIMENTS = ['ssp245', 'ssp370', 'ssp585']
EXPERIMENT_LABELS = {'ssp245': 'SSP2-4.5', 'ssp370': 'SSP3-7.0', 'ssp585': 'SSP5-8.5'}
IN_DIR = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max'
CONUS_SHP = '/pscratch/sd/e/ebercosh/WELDER2/cb_2018_us_nation_20m.shp'
OUT_FILE = 'paper_figure_4_2_corrected_vs_uncorrected.pdf'

# NOTE: the bias correction pipeline (HadISD_apply_windspeed_correction.py) currently
# writes NaN (not the documented uncorrected fallback) for grid cells outside CONUS
# and for CONUS cells without a usable mapping factor. NaN wind speed silently becomes
# 0 exceedance days downstream (NaN > threshold evaluates False), which would corrupt
# a corrected-minus-uncorrected difference outside CONUS. Masking to CONUS here works
# around that until the pipeline is fixed and rerun (see project memory).

THRESHOLD_MPH = 25
PERCENTILE    = 50
TARGET_YEAR   = 2050
HISTORICAL_TARGET_YEAR = 2004  # representative year the pipeline assigns to the 1994-2014 baseline
HISTORICAL_SOURCE_EXP  = 'ssp370'


def nearest_time(ds, year):
    times = ds.time.values
    idx = int(np.argmin(np.abs(times - year)))
    return float(times[idx])


def load_diff_slice(source_exp, target_year, conus_eroded_wgs84):
    corrected_nc = os.path.join(IN_DIR, f'WELDER2_multimodel_mean_windspeed_corrected_{source_exp}.nc')
    uncorrected_nc = os.path.join(IN_DIR, f'WELDER2_multimodel_mean_windspeed_uncorrected_{source_exp}.nc')

    ds_corr = xr.open_dataset(corrected_nc)
    ds_uncorr = xr.open_dataset(uncorrected_nc)

    year_corr = nearest_time(ds_corr, target_year)
    year_uncorr = nearest_time(ds_uncorr, target_year)

    da_corr = ds_corr['windspeed_days'].sel(
        threshold=THRESHOLD_MPH, percentile=PERCENTILE, time=year_corr)
    da_uncorr = ds_uncorr['windspeed_days'].sel(
        threshold=THRESHOLD_MPH, percentile=PERCENTILE, time=year_uncorr)

    diff = da_corr - da_uncorr

    lat = diff.latitude.values
    lon = diff.longitude.values

    diff_vals = diff.values.copy()
    for i in range(len(lat)):
        for j in range(len(lon)):
            point = Point(lon[j] - 360, lat[i])
            if not conus_eroded_wgs84.contains(point).any():
                diff_vals[i, j] = np.nan

    ds_corr.close()
    ds_uncorr.close()

    print(f"{source_exp}: corrected time slice {year_corr}, uncorrected time slice {year_uncorr}, "
          f"difference range (CONUS only): min={float(np.nanmin(diff_vals)):.2f}, "
          f"max={float(np.nanmax(diff_vals)):.2f}")

    return diff_vals, lat, lon


def plot_panel(ax, vals, lat, lon, vmin, vmax, title, draw_left_labels, draw_bottom_labels, panel_label):
    ax.coastlines('50m', linewidth=0.8)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())

    im = ax.pcolormesh(lon - 360, lat, vals,
                       transform=ccrs.PlateCarree(),
                       cmap='RdBu_r', vmin=vmin, vmax=vmax)

    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = draw_left_labels
    gl.bottom_labels = draw_bottom_labels
    gl.xlocator = mticker.FixedLocator([-120, -100, -80])
    gl.ylocator = mticker.FixedLocator([25, 35, 45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 9}
    gl.ylabel_style = {'size': 9}

    ax.set_title(title, fontsize=10, pad=4)
    ax.text(-0.02, 1.05, panel_label, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom', ha='left')
    return im


def main():
    # Erode the CONUS boundary inward by ~50 km (roughly matching the coarsest
    # model grid spacing used in the correction pipeline) to exclude coastal cells
    # contaminated by blending real corrected data with NaN-masked ocean cells
    # during bilinear regridding to the common 1x1 deg grid.
    conus_gdf = gpd.read_file(CONUS_SHP).to_crs('EPSG:5070')
    conus_eroded = conus_gdf.buffer(-50000)  # ~50 km inward, in meters (EPSG:5070 is equal-area)
    conus_eroded_wgs84 = gpd.GeoSeries(conus_eroded, crs='EPSG:5070').to_crs('EPSG:4326')

    ROWS = ['historical'] + EXPERIMENTS
    ROW_LABELS = {'historical': 'Historical', **EXPERIMENT_LABELS}

    panels = {}
    for row_key in ROWS:
        source_exp = HISTORICAL_SOURCE_EXP if row_key == 'historical' else row_key
        target_year = HISTORICAL_TARGET_YEAR if row_key == 'historical' else TARGET_YEAR
        panels[row_key] = load_diff_slice(source_exp, target_year, conus_eroded_wgs84)

    data_max = float(np.nanmax([np.nanmax(np.abs(vals)) for vals, _, _ in panels.values()]))
    vmin, vmax = -100.0, 100.0
    if data_max > vmax:
        print(f"Note: data max abs value {data_max:.2f} exceeds color scale bound "
              f"{vmax:.0f}; values will clip to the end color.")

    fig, axes = plt.subplots(2, 2, figsize=(13, 10),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fig.subplots_adjust(wspace=0.12, hspace=0.15)

    panel_layout = [['(a)', '(b)'], ['(c)', '(d)']]
    im = None
    for i, row_key in enumerate(ROWS):
        row, col = divmod(i, 2)
        vals, lat, lon = panels[row_key]
        im = plot_panel(axes[row, col], vals, lat, lon, vmin, vmax,
                        ROW_LABELS[row_key],
                        draw_left_labels=(col == 0),
                        draw_bottom_labels=(row == 1),
                        panel_label=panel_layout[row][col])

    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.06,
                        shrink=0.6, aspect=35)
    cbar.set_label('Corrected minus uncorrected exceedance days (days/year)', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE}')


if __name__ == '__main__':
    main()
