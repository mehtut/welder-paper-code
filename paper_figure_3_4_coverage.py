"""
paper_figure_3_4_coverage.py

Publication figure for Section 3.4: HadISD station coverage before and after
2D interpolation gap-filling, using EC-Earth3 r101i1p1f1 as the representative model.

Two-panel figure: (a) stations only, (b) after interpolation fill.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

MODEL = 'EC-Earth3'
ENSEMBLE = 'r101i1p1f1'

RAW_PKL  = f'mapping_factors_multiplicative_{MODEL}_{ENSEMBLE}.pkl'
FILL_PKL = f'mapping_factors_multiplicative_filled_{MODEL}_{ENSEMBLE}.pkl'
OUT_FILE = f'paper_figure_3_4_coverage_{MODEL}_{ENSEMBLE}.pdf'


def build_coverage_array(pkl_file):
    with open(pkl_file, 'rb') as f:
        mapping_factor_array = pickle.load(f)
    nrows = len(mapping_factor_array)
    ncols = len(mapping_factor_array[0])
    plotting_array = np.full([nrows, ncols], np.nan)
    for i in range(nrows):
        for j in range(ncols):
            if mapping_factor_array[i][j] != 0:
                plotting_array[i, j] = 1
    return np.ma.masked_invalid(plotting_array), nrows, ncols


def plot_panel(ax, plotting_array, nrows, ncols, label, draw_left_labels=True, draw_bottom_labels=False):
    lat_plot = np.linspace(21, 52, nrows)
    lon_plot = np.linspace(233, 295, ncols)

    ax.coastlines('50m', linewidth=0.8)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.5)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())

    ax.pcolormesh(lon_plot - 360, lat_plot, plotting_array,
                  transform=ccrs.PlateCarree(),
                  color='steelblue', edgecolor='none')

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

    ax.text(-0.05, 1.02, label, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom', ha='right')


def main():
    raw_array,  nrows, ncols = build_coverage_array(RAW_PKL)
    fill_array, _,     _     = build_coverage_array(FILL_PKL)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fig.subplots_adjust(hspace=0.12)

    plot_panel(axes[0], raw_array,  nrows, ncols, '(a)',
               draw_left_labels=True, draw_bottom_labels=False)
    plot_panel(axes[1], fill_array, nrows, ncols, '(b)',
               draw_left_labels=True, draw_bottom_labels=True)

    axes[0].set_title('Station-matched grid cells', fontsize=10, pad=4)
    axes[1].set_title('After 2D interpolation gap-filling', fontsize=10, pad=4)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE}')


if __name__ == '__main__':
    main()
