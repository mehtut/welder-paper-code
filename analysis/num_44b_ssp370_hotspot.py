"""Which models produce the largest SSP3-7.0 increase in the multi-model-mean change (2050 minus 2004, corrected daily-max, 25 mph, p50)?
Usage (eConda2): python num_44b_ssp370_hotspot.py {old|new}"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr, geopandas as gpd
import paper_figure_future_change_agreement as F
which = sys.argv[1]
F.IN_DIR = ('/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max' if which == 'old'
            else '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max')
conus = gpd.read_file(F.CONUS_SHP).to_crs('EPSG:4326').geometry
tgt = xr.Dataset({'lat': (['lat'], F.TARGET_LAT), 'lon': (['lon'], F.TARGET_LON)})
files = F.model_files_for_experiment('ssp370'); files.pop('CanESM5', None)
ch = {}
for m, fl in sorted(files.items()):
    h, f = F.compute_model_change(fl, tgt); ch[m] = (f - h)
stack = xr.concat([ch[m] for m in sorted(ch)], dim='model'); mmm = stack.mean('model')
vals = F.mask_to_conus(mmm.values, mmm.lat.values, mmm.lon.values, conus)
i, j = np.unravel_index(np.nanargmax(vals), vals.shape)
print(f'##### {which}: SSP3-7.0 multi-model-mean change maximum = {vals[i, j]:.1f} days/yr at lat {mmm.lat.values[i]:.0f}N, lon {mmm.lon.values[j] - 360:.0f}E')
print('per-model change at that cell (days/yr), and each model\'s own largest change inside CONUS:')
for m in sorted(ch):
    v = F.mask_to_conus(ch[m].values, mmm.lat.values, mmm.lon.values, conus)
    k, l = np.unravel_index(np.nanargmax(v), v.shape)
    print(f'  {m:15s} at that cell {ch[m].values[i, j]:+7.1f} | model max {np.nanmax(v):+7.1f} at {mmm.lat.values[k]:.0f}N,{mmm.lon.values[l] - 360:.0f}E | model min {np.nanmin(v):+7.1f}')
others = np.delete(np.array([ch[m].values[i, j] for m in sorted(ch)]), 0)
vals_m = {m: ch[m].values[i, j] for m in sorted(ch)}
mx = max(vals_m, key=vals_m.get)
rest = np.mean([v for m, v in vals_m.items() if m != mx])
print(f'largest contributor at that cell: {mx} ({vals_m[mx]:+.1f}); mean of the other 8 models there: {rest:+.1f}; multi-model mean {vals[i, j]:+.1f}')
