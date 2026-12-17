"""Numbers register, piece 2: Section 4.4 / Fig. 6 statistics.
Reuses the functions of paper_figure_future_change_agreement.py (same regridding, same agreement rule) and only swaps the input directory.
Usage (eConda2 env): python num_44_agreement.py {old|new}
For each scenario prints: models used and the calendar year actually used for 2050 per model (exposes the AWI-CM-1-1-MR 2039 fallback),
the fraction of CONUS cells with >= 6 of n models agreeing on the sign, and the min/max of the multi-model-mean change (CONUS only).
Also reports an 'AWI excluded' variant for SSP2-4.5 (8 models, 6 of 8 agree)."""
import sys, os, glob
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr, geopandas as gpd
import paper_figure_future_change_agreement as F

which = sys.argv[1]
F.IN_DIR = ('/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max' if which == 'old'
            else '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max')
conus = gpd.read_file(F.CONUS_SHP).to_crs('EPSG:4326').geometry


def year_used(flist):
    out = []
    for f in flist:
        ds = xr.open_dataset(f); out.append(F.nearest_time(ds, F.FUTURE_YEAR)); ds.close()
    return sorted(set(out))


def run(experiment, exclude):
    F.EXCLUDE_MODELS = set(exclude)
    mmm, agree, n = F.compute_agreement_panel(experiment)
    vals = F.mask_to_conus(mmm.values, mmm.lat.values, mmm.lon.values, conus)
    frac = float(np.nanmean(np.where(np.isnan(vals), np.nan, agree.values)))
    return n, frac, float(np.nanmin(vals)), float(np.nanmax(vals))


print(f"##### {which.upper()} outputs: {F.IN_DIR}")
for exp in F.EXPERIMENTS:
    files = F.model_files_for_experiment(exp)
    yrs = {m: year_used(fl) for m, fl in files.items() if m not in ('CanESM5',)}
    odd = {m: y for m, y in yrs.items() if y != [float(F.FUTURE_YEAR)]}
    print(f"\n{exp}: models {sorted(yrs)}; models whose nearest year to {F.FUTURE_YEAR} is NOT {F.FUTURE_YEAR}: {odd or 'none'}")
    n, frac, lo, hi = run(exp, {'CanESM5'})
    print(f"  as in the paper (all {n} models): {100*frac:.0f}% of CONUS cells with >=6/{n} agreement; mmm change range {lo:.1f} to {hi:.1f} days")
    if odd:
        n2, frac2, lo2, hi2 = run(exp, {'CanESM5'} | set(odd))
        print(f"  excluding {sorted(odd)} ({n2} models, >=6/{n2}): {100*frac2:.0f}% of CONUS cells agree; range {lo2:.1f} to {hi2:.1f} days")
