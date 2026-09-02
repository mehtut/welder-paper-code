"""
paper_figure_4_1_mapping_factors.py

Publication figure for Section 4.1: spatial pattern of multiplicative wind speed
mapping factors (adjustment factors) from EQM bias correction, shown for all
9 models in the WELDER ensemble (Table 1) to demonstrate that the west-of-Rockies
/ Great-Plains sign pattern is consistent across the full ensemble, not specific
to a single model.

Shows median quantile (q~0.5) mapping factors over CONUS.

3x3 panel figure (one panel per model), diverging colorbar centered at 1.0:
  > 1 = correction increases wind speeds (model underestimates)
  < 1 = correction decreases wind speeds (model overestimates)
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

MODELS = [
    ('AWI-CM-1-1-MR',   'r1i1p1f1'),
    ('BCC-CSM2-MR',     'r1i1p1f1'),
    ('CNRM-CM6-1',      'r1i1p1f2'),
    ('CNRM-ESM2-1',     'r1i1p1f2'),
    ('EC-Earth3',       'r4i1p1f1'),
    ('EC-Earth3-Veg',   'r4i1p1f1'),
    ('INM-CM4-8',       'r1i1p1f1'),
    ('INM-CM5-0',       'r1i1p1f1'),
    ('IPSL-CM6A-LR',    'r1i1p1f1'),
]

OUT_FILE = 'paper_figure_4_1_mapping_factors.pdf'

# median quantile index (0-based, out of 20 quantiles: 0.025 to 0.975 step 0.05)
MEDIAN_QUANTILE_IDX = 9  # quantile = 0.475, closest to 0.5


def build_af_array(pkl_file, quantile_idx):
    with open(pkl_file, 'rb') as f:
        mf = pickle.load(f)
    nrows = len(mf)
    ncols = len(mf[0])
    af_array = np.full([nrows, ncols], np.nan)
    for i in range(nrows):
        for j in range(ncols):
            if mf[i][j] != 0 and mf[i][j] is not None:
                af_array[i, j] = float(mf[i][j]['af'].values[0, quantile_idx])
    return af_array, nrows, ncols


def plot_panel(ax, af_masked, nrows, ncols, title, draw_left_labels, draw_bottom_labels, panel_label):
    lat_plot = np.linspace(21, 52, nrows)
    lon_plot = np.linspace(233, 295, ncols)

    ax.coastlines('50m', linewidth=0.6)
    ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.3)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())

    im = ax.pcolormesh(lon_plot - 360, lat_plot, af_masked,
                       transform=ccrs.PlateCarree(),
                       cmap='PiYG', vmin=0.0, vmax=2.0)

    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.3, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = draw_left_labels
    gl.bottom_labels = draw_bottom_labels
    gl.xlocator = mticker.FixedLocator([-120, -100, -80])
    gl.ylocator = mticker.FixedLocator([25, 35, 45])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 7}
    gl.ylabel_style = {'size': 7}

    ax.set_title(title, fontsize=9, pad=4)
    ax.text(-0.02, 1.05, panel_label, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom', ha='left')
    return im


def main():
    fig, axes = plt.subplots(3, 3, figsize=(13, 10),
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fig.subplots_adjust(wspace=0.08, hspace=0.15)

    panel_labels = [chr(ord('a') + i) for i in range(len(MODELS))]

    im = None
    for idx, (ax, (model, ensemble)) in enumerate(zip(axes.flat, MODELS)):
        row, col = divmod(idx, 3)
        pkl_file = f'mapping_factors_multiplicative_filled_{model}_{ensemble}.pkl'
        af_array, nrows, ncols = build_af_array(pkl_file, MEDIAN_QUANTILE_IDX)
        af_masked = np.ma.masked_invalid(af_array)
        im = plot_panel(ax, af_masked, nrows, ncols, model,
                        draw_left_labels=(col == 0), draw_bottom_labels=(row == 2),
                        panel_label=f'({panel_labels[idx]})')

    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.04,
                        shrink=0.5, aspect=35)
    cbar.set_label('Multiplicative adjustment factor', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    fig.savefig(OUT_FILE, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'Saved {OUT_FILE}')


if __name__ == '__main__':
    main()
