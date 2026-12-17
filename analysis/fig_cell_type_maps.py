"""SI figure: origin of the bias correction in each CONUS grid cell, nine models (from build_cell_masks.py output)."""
import sys
sys.dont_write_bytecode = True
import numpy as np, xarray as xr, geopandas as gpd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import cartopy.crs as ccrs

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/cell_masks'
SHP = '/pscratch/sd/e/ebercosh/WELDER2/cb_2018_us_nation_20m.shp'
OUT = '/global/u2/e/ebercosh/Python/WELDER_revision/figures/new/figS_cell_types.pdf'
MODELS = ['AWI-CM-1-1-MR', 'BCC-CSM2-MR', 'CNRM-CM6-1', 'CNRM-ESM2-1', 'EC-Earth3', 'EC-Earth3-Veg', 'INM-CM4-8', 'INM-CM5-0', 'IPSL-CM6A-LR']
cmap = ListedColormap(['#e6e6e6', '#0072B2', '#E69F00', '#D55E00']); norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4)
conus = gpd.read_file(SHP)
fig, axes = plt.subplots(3, 3, figsize=(12, 9), subplot_kw={'projection': ccrs.PlateCarree()})
for ax, m in zip(axes.ravel(), MODELS):
    ds = xr.open_dataset(f'{R}/WELDER2_cell_type_mask_{m}.nc')
    ct = ds.cell_type.values; lat = ds.lat.values; lon = ds.lon.values - 360.0
    dlat = np.abs(np.diff(lat)).mean(); dlon = np.abs(np.diff(lon)).mean()
    ax.pcolormesh(np.append(lon - dlon/2, lon[-1] + dlon/2), np.append(lat - dlat/2, lat[-1] + dlat/2), ct, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())
    conus.boundary.plot(ax=ax, color='k', linewidth=0.5, transform=ccrs.PlateCarree())
    ax.set_extent([-125, -66.5, 24, 50], crs=ccrs.PlateCarree())
    c = np.bincount(ct.ravel(), minlength=4); n = c[1] + c[2] + c[3]
    ax.set_title(f'{m}\n{n} CONUS cells\n{c[1]} station-calibrated, {c[2]} interpolated' + (f', {c[3]} uncorrected' if c[3] else ''), fontsize=11)
fig.legend(handles=[Patch(color='#0072B2', label='Station-calibrated'), Patch(color='#E69F00', label='Interpolated'),
                    Patch(color='#D55E00', label='Inside CONUS, uncorrected (none)'), Patch(color='#e6e6e6', label='Outside CONUS')],
           loc='lower center', ncol=4, fontsize=12, frameon=False)
fig.tight_layout(rect=[0, 0.05, 1, 0.96], h_pad=3); fig.savefig(OUT); print(OUT)
