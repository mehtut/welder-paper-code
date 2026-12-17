"""Tail sensitivity, stage B.

Applies four versions of the bias correction to the SAME raw daily-maximum model winds of the direct 2041-2060 window (SSP3-7.0, first member,
station-calibrated cells only) and compares the exceedance days per year at 15-85 mph:
    nq20_nearest   20 quantile nodes, nearest-node interpolation, constant extrapolation  (= the released product)
    nq20_linear    20 nodes, linear interpolation between nodes
    nq100_nearest  100 nodes (q = 0.005 ... 0.995), nearest-node
    nq100_linear   100 nodes, linear interpolation
The near-zero-factor rule (AF < 0.01 -> 1.0) is applied to every variant. As an integrity check the first variant is compared with the
product's own corrected file.
Usage (xsdbaConda): python tail_sensitivity.py MODEL MEMBER
"""
import sys, os, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
from HadISD_cv_evaluate import clamp_af   # same clamp as fix_zero_mapping_factors.py
import xsdba

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
MPH = 0.44704
THR = [15, 25, 35, 45, 55, 65, 75, 85]
model, member = sys.argv[1], sys.argv[2]
present = lambda x: not (isinstance(x, int) and x == 0)

m20 = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
m100 = pickle.load(open(f'{R}/sensitivity_mapping/mapping_factors_multiplicative_{model}_{member}_max_train1980-2014_nq100.pkl', 'rb'))
raw_ds = xr.open_dataset(f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_unadjusted_ssp370_calendar_2041_2060.nc')
prod = xr.open_dataset(f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_adjusted_ssp370_calendar_2041_2060.nc').windspeed.values
raw = raw_ds.windspeed.values; times = raw_ds.time.values; nt = raw.shape[0]; yrs = nt / 365.0
variants = {'nq20_nearest': (m20, 'nearest'), 'nq20_linear': (m20, 'linear'), 'nq100_nearest': (m100, 'nearest'), 'nq100_linear': (m100, 'linear')}
counts = {k: np.zeros(len(THR)) for k in variants}
ncell = 0; maxdiff = 0.0
cells = [(i, j) for i in range(raw.shape[1]) for j in range(raw.shape[2]) if present(m20[i][j]) and present(m100[i][j])]
for i, j in cells:
    series = xr.DataArray(raw[:, i, j], coords={'time': times}, dims=['time']); series.attrs['units'] = 'm/s'
    ncell += 1
    for name, (mp, interp) in variants.items():
        qm = xsdba.EmpiricalQuantileMapping.from_dataset(clamp_af(mp[i][j]))
        adj = np.asarray(qm.adjust(series, extrapolation='constant', interp=interp).values, dtype=float)
        counts[name] += np.array([(adj > t * MPH).sum() for t in THR]) / yrs
        if name == 'nq20_nearest':
            maxdiff = max(maxdiff, float(np.nanmax(np.abs(adj - prod[:, i, j]))))
print(f'##### {model} {member}: {ncell} station-calibrated cells, window of {nt} days ({yrs:.1f} years)')
print(f'integrity check: variant nq20_nearest vs the product\'s own corrected file, largest absolute difference = {maxdiff:.2e} m/s')
print(f"mean exceedance days per year per cell, by variant (and % change relative to the product):")
print(f"{'threshold':>10s} " + " ".join(f'{k:>22s}' for k in variants))
base = counts['nq20_nearest']
for k, t in enumerate(THR):
    cells_txt = []
    for name in variants:
        v = counts[name][k] / ncell
        d = '' if name == 'nq20_nearest' else (f' ({100 * (counts[name][k] / base[k] - 1):+5.1f}%)' if base[k] > 0 else ' (n/a)')
        cells_txt.append(f'{v:10.3f}{d:>12s}')
    print(f'{t:7d} mph ' + " ".join(f'{c:>22s}' for c in cells_txt))
