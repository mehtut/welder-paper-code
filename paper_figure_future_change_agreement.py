"""
paper_figure_future_change_agreement.py

Per Chris's review comment: to what extent do the 9 CMIP6 models agree on the
sign of the future change (2050 minus historical) in bias-corrected daily
maximum wind speed exceedance days (25 mph threshold, 50th percentile)?

For each of the 3 emissions scenarios, each model's own ensemble-mean change
is regridded to the common 1x1 deg grid (same regridding approach as
WELDER_wind_multimodel_mean.py, done per-model here instead of averaged away)
and its sign recorded. Shading shows the multi-model-mean change; hatching
marks grid cells where at least 6 of 9 models (2/3, Emily/Chris's agreed
threshold, 2026-08-27) agree on the sign of the change.

CanESM5 excluded (~2.8x2.8 deg, too coarse), matching every other multi-model
figure in the paper. Both 2004 (historical) and 2050 (future) fall well
inside every model's natural record and well before the driest per-scenario
end-year cutoff (2063), so the end-year-cutoff logic used for the full
multi-model-mean pipeline is not needed here.

Requires eConda2 environment (xesmf 0.8.8, geopandas, cartopy).
"""

import os
import glob
import re
import numpy as np
import xarray as xr
import xesmf as xe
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
OUT_FILE = 'paper_figure_future_change_agreement.pdf'

THRESHOLD_MPH = 25
PERCENTILE = 50
HISTORICAL_YEAR = 2004
FUTURE_YEAR = 2050
AGREEMENT_THRESHOLD = 6  # of 9 models (2/3), Emily/Chris agreed 2026-08-27

EXCLUDE_MODELS = {'CanESM5'}

ensemble_pattern = re.compile(r'(r\d+i\d+p\d+f\d+)')

# 1x1 degree target grid, same extent/spacing as WELDER_wind_multimodel_mean.py
TARGET_LAT = np.arange(21.0, 53.0, 1.0)
TARGET_LON = np.arange(233.0, 296.0, 1.0)


def nearest_time(ds, year):
    times = ds.time.values
    idx = int(np.argmin(np.abs(times - year)))
    return float(times[idx])


def model_files_for_experiment(experiment):
    files = sorted(glob.glob(os.path.join(
        IN_DIR, f'WELDER2_global_*_windspeed_corrected_{experiment}.nc')))
    model_files = {}
    for f in files:
        bn = os.path.basename(f)
        match = ensemble_pattern.search(bn)
        if not match:
            continue
        ens = match.group(1)
        model = bn.replace('WELDER2_global_', '').replace(
            f'_{ens}_windspeed_corrected_{experiment}.nc', '')
        model_files.setdefault(model, []).append(f)
    return model_files


def compute_model_change(flist, ds_target):
    """Ensemble-mean historical and future slices for one model, each
    regridded to the common 1x1 grid, returned as (hist, future) DataArrays."""
    hist_arrays = []
    future_arrays = []
    regridder = None

    for f in flist:
        ds = xr.open_dataset(f)
        da = ds['windspeed_days'].sel(threshold=THRESHOLD_MPH, percentile=PERCENTILE)
        year_hist = nearest_time(ds, HISTORICAL_YEAR)
        year_future = nearest_time(ds, FUTURE_YEAR)
        da_hist = da.sel(time=year_hist).rename({'latitude': 'lat', 'longitude': 'lon'})
        da_future = da.sel(time=year_future).rename({'latitude': 'lat', 'longitude': 'lon'})

        if regridder is None:
            regridder = xe.Regridder(da_hist, ds_target, method='bilinear')

        hist_arrays.append(regridder(da_hist))
        future_arrays.append(regridder(da_future))
        ds.close()

    hist_mean = xr.concat(hist_arrays, dim='ensemble').mean(dim='ensemble')
    future_mean = xr.concat(future_arrays, dim='ensemble').mean(dim='ensemble')
    return hist_mean, future_mean


def compute_agreement_panel(experiment):
    ds_target = xr.Dataset({'lat': (['lat'], TARGET_LAT), 'lon': (['lon'], TARGET_LON)})
    model_files = model_files_for_experiment(experiment)

    changes = []
    used_models = []
    for model, flist in sorted(model_files.items()):
        if model in EXCLUDE_MODELS:
            continue
        print(f"  {model}: {len(flist)} ensemble(s)")
        hist_mean, future_mean = compute_model_change(flist, ds_target)
        changes.append(future_mean - hist_mean)
        used_models.append(model)

    n_models = len(changes)
    print(f"{experiment}: {n_models} models used: {used_models}")

    change_stack = xr.concat(changes, dim='model')
    mmm_change = change_stack.mean(dim='model')

    n_pos = (change_stack > 0).sum(dim='model')
    n_neg = (change_stack < 0).sum(dim='model')
    agree_count = xr.where(n_pos >= n_neg, n_pos, n_neg)
    agree_mask = (agree_count >= AGREEMENT_THRESHOLD)

    return mmm_change, agree_mask, n_models


def mask_to_conus(vals, lat, lon, conus_wgs84):
    out = vals.copy()
    for i in range(len(lat)):
        for j in range(len(lon)):
            point = Point(lon[j] - 360, lat[i])
            if not conus_wgs84.contains(point).any():
                out[i, j] = np.nan
    return out


def plot_panel(ax, vals, agree, lat, lon, vmin, vmax, title, draw_left_labels,
               draw_bottom_labels, panel_label):
    ax.coastlines('50m', linewidth=0.8)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())

    im = ax.pcolormesh(lon - 360, lat, vals,
                        transform=ccrs.PlateCarree(),
                        cmap='RdBu_r', vmin=vmin, vmax=vmax)

    # Hatch overlay where >= AGREEMENT_THRESHOLD of 9 models agree on sign.
    agree_int = np.where(np.isnan(vals), 0, agree.astype(int))
    ax.contourf(lon - 360, lat, agree_int, levels=[0.5, 1.5],
                colors='none', hatches=['///'],
                transform=ccrs.PlateCarree())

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
    conus_gdf = gpd.read_file(CONUS_SHP).to_crs('EPSG:4326')
    conus_wgs84 = conus_gdf.geometry

    panels = {}
    for experiment in EXPERIMENTS:
        print(f"\n{experiment}:")
        mmm_change, agree_mask, n_models = compute_agreement_panel(experiment)
        lat = mmm_change.lat.values
        lon = mmm_change.lon.values
        vals = mask_to_conus(mmm_change.values, lat, lon, conus_wgs84)
        agree = agree_mask.values
        panels[experiment] = (vals, agree, lat, lon)
        print(f"  multi-model-mean change range (CONUS only): "
              f"min={float(np.nanmin(vals)):.2f}, max={float(np.nanmax(vals)):.2f}")
        frac_agree = float(np.nanmean(np.where(np.isnan(vals), np.nan, agree)))
        print(f"  fraction of CONUS cells with >= {AGREEMENT_THRESHOLD}/{n_models} "
              f"model agreement: {frac_agree:.2f}")

    data_max = float(np.nanmax([np.nanmax(np.abs(vals)) for vals, _, _, _ in panels.values()]))
    vmin, vmax = -20.0, 20.0
    if data_max > vmax:
        print(f"Note: data max abs value {data_max:.2f} exceeds color scale bound "
              f"{vmax:.0f}; values will clip to the end color.")

    fig, axes = plt.subplots(3, 1, figsize=(7, 13),
                              subplot_kw={'projection': ccrs.PlateCarree()})
    fig.subplots_adjust(hspace=0.18)

    panel_labels = ['(a)', '(b)', '(c)']
    im = None
    for row, experiment in enumerate(EXPERIMENTS):
        vals, agree, lat, lon = panels[experiment]
        im = plot_panel(axes[row], vals, agree, lat, lon, vmin, vmax,
                         EXPERIMENT_LABELS[experiment],
                         draw_left_labels=True, draw_bottom_labels=(row == 2),
                         panel_label=panel_labels[row])

    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.05,
                         shrink=0.8, aspect=35)
    cbar.set_label('2050 minus historical exceedance days (days/year)', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE}')


if __name__ == '__main__':
    main()
