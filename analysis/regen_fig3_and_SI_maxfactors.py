"""Regenerate Fig 3 (daily-AVERAGE mapping factors, q=0.475) from the post-fix pickles and build an SI figure of
daily-MAX mapping factors at q=0.475 and q=0.975 (top node). Same members, grid and colour conventions as
paper_figure_4_1_mapping_factors.py. Output: WELDER_revision/figures/new/."""
import pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
import cartopy.crs as ccrs, cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

SRC = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/mapping_factors/'
OUT = '/global/u2/e/ebercosh/Python/WELDER_revision/figures/new/'
MODELS = [('AWI-CM-1-1-MR','r1i1p1f1'),('BCC-CSM2-MR','r1i1p1f1'),('CNRM-CM6-1','r1i1p1f2'),('CNRM-ESM2-1','r1i1p1f2'),
          ('EC-Earth3','r4i1p1f1'),('EC-Earth3-Veg','r4i1p1f1'),('INM-CM4-8','r1i1p1f1'),('INM-CM5-0','r1i1p1f1'),('IPSL-CM6A-LR','r1i1p1f1')]

def af_grid(model, ens, tag, node):
    d = pickle.load(open(f'{SRC}mapping_factors_multiplicative_filled_{model}_{ens}{tag}.pkl', 'rb'))
    a = np.full((len(d), len(d[0])), np.nan)
    for i, row in enumerate(d):
        for j, c in enumerate(row):
            if not (isinstance(c, int) and c == 0):
                a[i, j] = float(c['af'].values[0, node])
    return a

def panel(ax, a, title, label, left, bottom, norm=None, vmin=None, vmax=None):
    nr, nc = a.shape
    lat = np.linspace(21, 52, nr); lon = np.linspace(233, 295, nc)
    ax.coastlines('50m', linewidth=0.6); ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=0.3)
    ax.add_feature(cfeature.OCEAN, facecolor='lightgray'); ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    ax.set_extent([-127, -65, 21, 52], crs=ccrs.PlateCarree())
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    im = ax.pcolormesh(lon - 360, lat, np.ma.masked_invalid(a), transform=ccrs.PlateCarree(), cmap='PiYG', **kw)
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.3, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False; gl.right_labels = False; gl.left_labels = left; gl.bottom_labels = bottom
    gl.xlocator = mticker.FixedLocator([-120, -100, -80]); gl.ylocator = mticker.FixedLocator([25, 35, 45])
    gl.xformatter = LONGITUDE_FORMATTER; gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {'size': 7}; gl.ylabel_style = {'size': 7}
    ax.set_title(title, fontsize=9, pad=4)
    ax.text(-0.02, 1.05, label, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')
    return im

# --- Fig 3: daily-average, q=0.475, vmin 0 vmax 2 (as submitted) ---
fig, axes = plt.subplots(3, 3, figsize=(13, 10), subplot_kw={'projection': ccrs.PlateCarree()})
fig.subplots_adjust(wspace=0.08, hspace=0.15)
for k, (ax, (m, e)) in enumerate(zip(axes.flat, MODELS)):
    r, c = divmod(k, 3)
    im = panel(ax, af_grid(m, e, '', 9), m, f'({chr(97+k)})', c == 0, r == 2, vmin=0.0, vmax=2.0)
cb = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.04, shrink=0.5, aspect=35)
cb.set_label('Multiplicative adjustment factor', fontsize=10); cb.ax.tick_params(labelsize=9)
fig.savefig(OUT + 'fig3_mapping_factors_avg.pdf', bbox_inches='tight', dpi=300); plt.close(fig)

# --- SI: daily-max, q=0.475 (a-i) and q=0.975 (j-r) ---
norm = TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=4.5)
fig, axes = plt.subplots(6, 3, figsize=(13, 20), subplot_kw={'projection': ccrs.PlateCarree()})
fig.subplots_adjust(wspace=0.08, hspace=0.22)
for blk, node in enumerate((9, 19)):
    for k, (m, e) in enumerate(MODELS):
        r, c = divmod(k, 3); r += 3 * blk
        qlab = 'q = 0.475' if node == 9 else 'q = 0.975'
        im = panel(axes[r, c], af_grid(m, e, '_max', node), f'{m} ({qlab})', f'({chr(97 + 9*blk + k)})', c == 0, r in (2, 5), norm=norm)
cb = fig.colorbar(im, ax=axes, orientation='horizontal', pad=0.025, shrink=0.5, aspect=35)
cb.set_label('Multiplicative adjustment factor (daily maximum)', fontsize=10); cb.ax.tick_params(labelsize=9)
fig.savefig(OUT + 'figS_maxfactors_q0475_q0975.pdf', bbox_inches='tight', dpi=200); plt.close(fig)
print('done')
