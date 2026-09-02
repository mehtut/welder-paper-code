"""
paper_figure_4_3_max_vs_avg.py

Publication figure for Section 4.3: spatial comparison of bias-corrected
exceedance days derived from daily-maximum vs. daily-average wind speed,
using the multi-model mean (25 mph threshold, 50th percentile), for the
historical baseline (1994-2014) and ssp3-7.0 (2050).

Four-panel CONUS map (2x2): rows = historical baseline, ssp3-7.0,
columns = (daily maximum, daily average), sharing one color scale so
magnitude is directly comparable across all panels.

Trimmed from an earlier 8-panel version (historical + all three SSPs) after
checking whether the daily-max-minus-daily-avg gap actually varies by
scenario: spatial correlation of the gap between ssp245/ssp370/ssp585 was
>=0.99 and CONUS-mean gap varied by <1 day/year across scenarios (see
check_max_avg_gap_scenario_stability.py). ssp3-7.0 is shown as representative;
Section 4.3 text should note the pattern was nearly identical across
scenarios so the other two SSP panels aren't needed. Trimmed 2026-08-28.

The historical row is sourced from the ssp370 multi-model-mean files. The
1994-2014 historical baseline is recomputed independently per experiment by
the underlying pipeline (redundant but deterministic), so its value differs
slightly (<1%) depending on which experiment's file it's read from -- driven
by how many ensemble members per model happen to be available in that
experiment's file, not by any real difference in historical wind speed.
ssp370 has the most ensemble members per model on average, so it gives the
most-averaged (best-sampled) historical estimate. Historical row added per
Chris/Mark's review comment on Fig. 5, 2026-08-25.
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

EXPERIMENTS = ['ssp370']
EXPERIMENT_LABELS = {'ssp370': 'SSP3-7.0'}
AVG_DIR = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds'
MAX_DIR = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max'
CONUS_SHP = '/pscratch/sd/e/ebercosh/WELDER2/cb_2018_us_nation_20m.shp'
OUT_FILE = 'paper_figure_4_3_max_vs_avg.pdf'

# NOTE: the bias correction pipeline currently writes NaN (not the documented
# uncorrected fallback) for non-CONUS grid cells, and NaN silently becomes 0
# exceedance days downstream. Masking to CONUS (eroded ~50km inward to also
# exclude coastal cells contaminated via bilinear regridding) works around this.
# Same workaround as paper_figure_4_2_corrected_vs_uncorrected.py.

THRESHOLD_MPH = 25
PERCENTILE    = 50
TARGET_YEAR   = 2050
HISTORICAL_TARGET_YEAR = 2004  # representative year the pipeline assigns to the 1994-2014 baseline
HISTORICAL_SOURCE_EXP  = 'ssp370'


def nearest_time(ds, year):
    times = ds.time.values
    idx = int(np.argmin(np.abs(times - year)))
    return float(times[idx])


def load_masked_slice(nc_file, target_year, conus_eroded_wgs84):
    ds = xr.open_dataset(nc_file)
    year = nearest_time(ds, target_year)
    da = ds['windspeed_days'].sel(threshold=THRESHOLD_MPH, percentile=PERCENTILE, time=year)

    lat = da.latitude.values
    lon = da.longitude.values

    vals = da.values.copy()
    for i in range(len(lat)):
        for j in range(len(lon)):
            point = Point(lon[j] - 360, lat[i])
            if not conus_eroded_wgs84.contains(point).any():
                vals[i, j] = np.nan

    ds.close()
    return vals, lat, lon, year


def plot_panel(ax, vals, lat, lon, vmin, vmax, title, draw_left_labels, draw_bottom_labels, panel_label):
    ax.coastlines('50m', linewidth=0.8)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())

    im = ax.pcolormesh(lon - 360, lat, vals,
                       transform=ccrs.PlateCarree(),
                       cmap='YlOrRd', vmin=vmin, vmax=vmax)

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
    conus_gdf = gpd.read_file(CONUS_SHP).to_crs('EPSG:5070')
    conus_eroded = conus_gdf.buffer(-50000)  # ~50 km inward, in meters (EPSG:5070 is equal-area)
    conus_eroded_wgs84 = gpd.GeoSeries(conus_eroded, crs='EPSG:5070').to_crs('EPSG:4326')

    ROWS = ['historical'] + EXPERIMENTS
    ROW_LABELS = {'historical': 'Historical', **EXPERIMENT_LABELS}

    panels = {}
    for row_key in ROWS:
        source_exp = HISTORICAL_SOURCE_EXP if row_key == 'historical' else row_key
        target_year = HISTORICAL_TARGET_YEAR if row_key == 'historical' else TARGET_YEAR
        max_nc = os.path.join(MAX_DIR, f'WELDER2_multimodel_mean_windspeed_corrected_{source_exp}.nc')
        avg_nc = os.path.join(AVG_DIR, f'WELDER2_multimodel_mean_windspeed_corrected_{source_exp}.nc')
        vals_max, lat_max, lon_max, year_max = load_masked_slice(max_nc, target_year, conus_eroded_wgs84)
        vals_avg, lat_avg, lon_avg, year_avg = load_masked_slice(avg_nc, target_year, conus_eroded_wgs84)
        print(f"{row_key}: daily max time slice {year_max}, daily avg time slice {year_avg}")
        panels[row_key] = {
            'max': (vals_max, lat_max, lon_max),
            'avg': (vals_avg, lat_avg, lon_avg),
        }

    data_max = float(np.nanmax([
        np.nanmax(vals) for row_key in ROWS for vals, _, _ in panels[row_key].values()
    ]))
    vmin, vmax = 0.0, 100.0
    print(f"Shared color scale: {vmin:.2f} to {vmax:.2f} days/year "
          f"(data max = {data_max:.2f}, values above {vmax:.0f} will clip to the top color)")

    fig, axes = plt.subplots(2, 2, figsize=(13, 10),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fig.subplots_adjust(wspace=0.12, hspace=0.15)

    panel_letters = [['(a)', '(b)'], ['(c)', '(d)']]
    col_titles = ['Daily maximum', 'Daily average']
    im = None
    for row, row_key in enumerate(ROWS):
        is_bottom_row = (row == len(ROWS) - 1)
        for col, mode in enumerate(['max', 'avg']):
            vals, lat, lon = panels[row_key][mode]
            title = f'{col_titles[col]} ({ROW_LABELS[row_key]})'
            im = plot_panel(axes[row, col], vals, lat, lon, vmin, vmax, title,
                            draw_left_labels=True, draw_bottom_labels=is_bottom_row,
                            panel_label=panel_letters[row][col])

    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.05,
                        shrink=0.5, aspect=35)
    cbar.set_label('Exceedance days per year', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE}')


if __name__ == '__main__':
    main()
