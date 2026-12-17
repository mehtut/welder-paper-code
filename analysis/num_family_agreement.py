"""Does model-family dependence change the sign-agreement result? Reuses paper_figure_future_change_agreement (same regridding, same per-model
change = 2050 minus 2004 with members averaged within model, same sign rule: zero changes count for neither sign). Standard warming-level 2050, daily-max corrected data.
Variants per scenario:
  full      : all models with a true 2050 (SSP2-4.5 drops AWI, as in Fig. 6)
  one/family: keep one model of each lineage pair (CNRM-CM6-1|CNRM-ESM2-1, EC-Earth3|EC-Earth3-Veg, INM-CM4-8|INM-CM5-0); all 8 combinations
  family-mean: average the two models of each pair first (6 units; 5 for SSP2-4.5 without AWI)
Agreement rule: at least ceil(2n/3) of n units agree on the sign (9->6, 8->6, 6->4, 5->4)."""
import sys, math, itertools
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr, geopandas as gpd
import paper_figure_future_change_agreement as F
F.IN_DIR = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max'
conus = gpd.read_file(F.CONUS_SHP).to_crs('EPSG:4326').geometry
PAIRS = [('CNRM-CM6-1', 'CNRM-ESM2-1'), ('EC-Earth3', 'EC-Earth3-Veg'), ('INM-CM4-8', 'INM-CM5-0')]
ds_target = xr.Dataset({'lat': (['lat'], F.TARGET_LAT), 'lon': (['lon'], F.TARGET_LON)})

def summarize(stack):
    n = stack.sizes['unit']; thr = math.ceil(2 * n / 3)
    npos = (stack > 0).sum('unit'); nneg = (stack < 0).sum('unit'); agree = xr.where(npos >= nneg, npos, nneg) >= thr
    mean = stack.mean('unit')
    v = F.mask_to_conus(mean.values, mean.lat.values, mean.lon.values, conus)
    a = F.mask_to_conus(agree.values.astype(float), mean.lat.values, mean.lon.values, conus)
    return n, thr, float(np.nanmean(a)), float(np.nanmin(v)), float(np.nanmax(v)), mean

for exp in F.EXPERIMENTS:
    files = F.model_files_for_experiment(exp)
    ch = {}
    for m, fl in sorted(files.items()):
        if m in ('CanESM5',) or (exp == 'ssp245' and m == 'AWI-CM-1-1-MR'): continue
        h, f = F.compute_model_change(fl, ds_target); ch[m] = f - h
    print(f'\n##### {exp}: models {sorted(ch)}', flush=True)
    fullstack = xr.concat(list(ch.values()), dim='unit'); n, thr, fr, lo, hi, fullmean = summarize(fullstack)
    print(f'  full ({n} models, >= {thr}): agreement {100*fr:.0f}% ; mmm change {lo:.1f} to {hi:.1f}')
    singles = [m for m in ch if not any(m in p for p in PAIRS)]
    res = []
    for combo in itertools.product(*PAIRS):
        keep = singles + list(combo); st = xr.concat([ch[m] for m in keep], dim='unit'); n, thr, fr, lo, hi, mean = summarize(st)
        sign_match = float(np.nanmean(np.where(np.isnan(F.mask_to_conus(mean.values, mean.lat.values, mean.lon.values, conus)), np.nan,
                                               (np.sign(mean.values) == np.sign(fullmean.values)).astype(float))))
        res.append((fr, lo, hi, sign_match, combo)); print(f'  one/family {combo}: {n} models, >= {thr}: agreement {100*fr:.0f}% ; mmm {lo:.1f} to {hi:.1f}; sign of mean matches full in {100*sign_match:.0f}% of cells', flush=True)
    fr_ = [r[0] for r in res]; print(f'  one/family summary over 8 combinations: agreement {100*min(fr_):.0f}-{100*max(fr_):.0f}% ; mean-change range {min(r[1] for r in res):.1f} to {max(r[2] for r in res):.1f}')
    units = [ch[m] for m in singles] + [(ch[a] + ch[b]) / 2 for a, b in PAIRS if a in ch and b in ch]
    n, thr, fr, lo, hi, _ = summarize(xr.concat(units, dim='unit'))
    print(f'  family-mean ({n} units, >= {thr}): agreement {100*fr:.0f}% ; change {lo:.1f} to {hi:.1f}')
