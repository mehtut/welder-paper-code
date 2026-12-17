"""Numbers register, piece 2b: Sec 4.4 / Fig. 6 statistics with the DIRECT 2041-2060 window for all nine models.
Future = *_direct_2041-2060.nc (no interpolation); baseline = 2004 slice of the standard corrected file (same as submitted Fig 6).
Usage (eConda2): python num_44d_direct_agreement.py   (rerun-dir outputs, daily-max product)"""
import sys, os, glob, re
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr, xesmf as xe, geopandas as gpd
import paper_figure_future_change_agreement as F

F.IN_DIR = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max'
conus = gpd.read_file(F.CONUS_SHP).to_crs('EPSG:4326').geometry


def model_change(flist, ds_target):
    hs, fs, rg = [], [], None
    for f in flist:
        dfile = f.replace('.nc', '_direct_2041-2060.nc')
        ds = xr.open_dataset(f)
        h = ds['windspeed_days'].sel(threshold=F.THRESHOLD_MPH, percentile=F.PERCENTILE).sel(
            time=F.nearest_time(ds, F.HISTORICAL_YEAR)).rename({'latitude': 'lat', 'longitude': 'lon'})
        dd = xr.open_dataset(dfile)
        u = dd['windspeed_days'].sel(threshold=F.THRESHOLD_MPH, percentile=F.PERCENTILE).rename({'latitude': 'lat', 'longitude': 'lon'})
        if rg is None:
            rg = xe.Regridder(h, ds_target, method='bilinear')
        hs.append(rg(h)); fs.append(rg(u)); ds.close(); dd.close()
    return (xr.concat(hs, 'e').mean('e'), xr.concat(fs, 'e').mean('e'))

F.compute_model_change = model_change
print('#####', F.IN_DIR, '(direct 2041-2060 window)')
for exp in F.EXPERIMENTS:
    F.EXCLUDE_MODELS = {'CanESM5'}
    mmm, agree, n = F.compute_agreement_panel(exp)
    v = F.mask_to_conus(mmm.values, mmm.lat.values, mmm.lon.values, conus)
    frac = float(np.nanmean(np.where(np.isnan(v), np.nan, agree.values)))
    print(f"{exp}: {n} models, {100*frac:.0f}% CONUS cells >=6/{n} agree; mmm change {np.nanmin(v):.1f} to {np.nanmax(v):.1f} days")
