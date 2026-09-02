"""
paper_figure_1_station_map.py

Publication Figure 1, two-panel: (a) spatial distribution of HadISD stations
(WMO IDs beginning with '7') used for wind speed bias correction over the
contiguous United States (CONUS), (b) CONUS terrain elevation for reference,
derived from ERA5 invariant surface geopotential.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import geopandas as gpd
from shapely.geometry import Point
import xarray as xr

STATION_INFO_CSV = 'hadisd_station_info_v343_2025f.csv'
CONUS_SHAPEFILE = '../cb_2018_us_nation_20m.shp'
ERA5_GEOPOTENTIAL_NC = ('/global/cfs/projectdirs/m3522/datalake/ERA5/e5.oper.invariant/197901/'
                        'e5.oper.invariant.128_129_z.ll025sc.1979010100_1979010100.nc')
GRAVITY = 9.80665
OUT_FILE = 'paper_figure_1_station_map.pdf'

# CONUS bounding box used elsewhere in the pipeline (see load_cmip6_data in
# HadISD_windspeed_correction.py); the shapefile itself covers the whole US
# including Alaska, Hawaii, and territories, so this box is also needed to
# exclude those along with non-US WMO region 7 stations (Canada, Mexico, etc.)
CONUS_LAT_RANGE = (21, 52)
CONUS_LON_RANGE = (-127, -65)

# Land-only portion of the 'terrain' colormap (skips the blue below-sea-level
# segment, since our elevation data is clipped at 0 and has no bathymetry).
TERRAIN_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'terrain_land', plt.cm.terrain(np.linspace(0.25, 1.0, 256)))


def open_csv_file(csv_file):
    f = open(csv_file, 'rt', encoding='utf-8-sig')
    reader = csv.reader(f)
    headers = next(reader, None)
    column = {h: [] for h in headers}
    for row in reader:
        for h, v in zip(headers, row):
            column[h].append(v)
    return column


def load_stations(conus_gdf):
    file_dic = open_csv_file(STATION_INFO_CSV)
    lats, lons = [], []
    for row_index in range(len(file_dic['STATION'])):
        if file_dic['STATION'][row_index][0] != '7':
            continue
        lat = float(file_dic['LATITUDE'][row_index])
        lon = float(file_dic['LONGITUDE'][row_index])
        if not (CONUS_LAT_RANGE[0] <= lat <= CONUS_LAT_RANGE[1] and
                CONUS_LON_RANGE[0] <= lon <= CONUS_LON_RANGE[1]):
            continue
        if not conus_gdf.contains(Point(lon, lat)).any():
            continue
        lats.append(lat)
        lons.append(lon)
    return lats, lons


def load_terrain():
    ds = xr.open_dataset(ERA5_GEOPOTENTIAL_NC)
    lon_min = CONUS_LON_RANGE[0] + 360
    lon_max = CONUS_LON_RANGE[1] + 360
    sub = ds.sel(latitude=slice(CONUS_LAT_RANGE[1], CONUS_LAT_RANGE[0]),
                 longitude=slice(lon_min, lon_max))
    elevation = (sub['Z'].isel(time=0) / GRAVITY).clip(min=0)
    return elevation.longitude.values - 360, elevation.latitude.values, elevation.values


def add_base_features(ax):
    ax.coastlines('50m', linewidth=0.8)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())


def add_gridlines(ax, draw_left_labels, draw_bottom_labels):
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


def main():
    conus_gdf = gpd.read_file(CONUS_SHAPEFILE)
    lats, lons = load_stations(conus_gdf)
    terrain_lon, terrain_lat, terrain_elev = load_terrain()

    fig = plt.figure(figsize=(8, 9.3))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.06], hspace=0.3)
    ax_stations = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
    ax_terrain = fig.add_subplot(gs[1], projection=ccrs.PlateCarree())
    cax = fig.add_subplot(gs[2])

    add_base_features(ax_stations)
    ax_stations.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax_stations.plot(lons, lats, color='steelblue', marker='o', markersize=1.5,
                      linestyle='none', transform=ccrs.PlateCarree())
    add_gridlines(ax_stations, draw_left_labels=True, draw_bottom_labels=False)
    ax_stations.text(-0.05, 1.02, '(a)', transform=ax_stations.transAxes,
                      fontsize=11, fontweight='bold', va='bottom', ha='right')
    ax_stations.set_title(f'HadISD station locations (n = {len(lats)})', fontsize=10, pad=4)

    add_base_features(ax_terrain)
    im = ax_terrain.pcolormesh(terrain_lon, terrain_lat, terrain_elev,
                               transform=ccrs.PlateCarree(),
                               cmap=TERRAIN_CMAP, vmin=0, shading='auto', zorder=1)
    ax_terrain.add_feature(cfeature.OCEAN, facecolor='lightgray', zorder=2)
    add_gridlines(ax_terrain, draw_left_labels=True, draw_bottom_labels=True)
    ax_terrain.text(-0.05, 1.02, '(b)', transform=ax_terrain.transAxes,
                     fontsize=11, fontweight='bold', va='bottom', ha='right')
    ax_terrain.set_title('Terrain elevation', fontsize=10, pad=4)

    cax_pos = cax.get_position()
    pos_terrain = ax_terrain.get_position()
    cax_width = cax_pos.width * 0.7
    gap = 0.03
    new_y0 = pos_terrain.y0 - gap - cax_pos.height
    cax.set_position([cax_pos.x0 + (cax_pos.width - cax_width) / 2, new_y0,
                      cax_width, cax_pos.height])
    cbar = fig.colorbar(im, cax=cax, orientation='horizontal')
    cbar.set_label('Elevation (m)', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE} ({len(lats)} stations)')


if __name__ == '__main__':
    main()
