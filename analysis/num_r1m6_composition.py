"""Effect of AWI-CM-1-1-MR on SSP2-4.5 multi-model mean at 2004 (9 vs 8 models), 25 mph p50, daily-max rerun outputs.
Reuses the submitted Fig 6 helpers (regridding to 1x1 deg, per-model ensemble mean)."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
import paper_figure_future_change_agreement as F
F.IN_DIR = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max'
tgt = xr.Dataset({'lat': (['lat'], F.TARGET_LAT), 'lon': (['lon'], F.TARGET_LON)})
mf = F.model_files_for_experiment('ssp245')
hist = {}
for m, fl in sorted(mf.items()):
    if m in F.EXCLUDE_MODELS: continue
    h, f = F.compute_model_change(fl, tgt)
    hist[m] = h
    print(m, len(fl), 'members; CONUS-mean 2004 =', float(h.mean(skipna=True)))
m9 = xr.concat(list(hist.values()), dim='model').mean('model', skipna=True)
m8 = xr.concat([v for k, v in hist.items() if k != 'AWI-CM-1-1-MR'], dim='model').mean('model', skipna=True)
d = (m9 - m8).where(m9.notnull())
print('models 9/8:', len(hist), len(hist)-1)
print('9-model CONUS mean %.3f, 8-model %.3f, diff (9-8) %.3f d/yr' % (float(m9.mean(skipna=True)), float(m8.mean(skipna=True)), float(d.mean(skipna=True))))
print('abs diff: mean %.3f, max %.3f d/yr' % (float(abs(d).mean(skipna=True)), float(abs(d).max(skipna=True))))
