"""Station-aggregation and monotonicity diagnostics (read-only; uses the station cache, cellinfo, filled mapping pickles and cell-type masks).

A. Station aggregation: in cells where several stations are averaged ('multi' cells), how much does averaging lower the observed upper tail?
   ratio = statistic of the station-averaged daily-maximum series / mean of the same statistic over the individual station series (1980-2014).
   Statistics: 97.5th pct (top node), 99th pct, mean annual maximum (years with >= 250 valid days). Also the share of station-calibrated cells that are multi.
B. Shape of the adjustment function (filled mapping factors, daily-max product, after the AF<0.01 reset): with nearest-node interpolation the factor is a
   step function, so the corrected value falls at a node boundary wherever af[k+1] < af[k] (a drop of 1 - af[k+1]/af[k]). Reported separately for station-calibrated
   and interpolated cells: share of cells with any drop, and the largest drop per cell (median, 90th pct, max). Also whether the corrected node values hist_q*af
   increase with quantile.
Usage: python station_agg_and_monotonic.py   (eConda2)
"""
import sys, os, pickle
sys.dont_write_bytecode = True
import numpy as np, xarray as xr
R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
CACHE = f'{R}/station_cache'
MODELS = [('AWI-CM-1-1-MR','r1i1p1f1'),('BCC-CSM2-MR','r1i1p1f1'),('CNRM-CM6-1','r1i1p1f2'),('CNRM-ESM2-1','r1i1p1f2'),('EC-Earth3','r4i1p1f1'),
          ('EC-Earth3-Veg','r4i1p1f1'),('INM-CM4-8','r1i1p1f1'),('INM-CM5-0','r1i1p1f1'),('IPSL-CM6A-LR','r1i1p1f1')]
days = np.arange('1980-01-01', '2015-01-01', dtype='datetime64[D]')
years = days.astype('datetime64[Y]').astype(int) + 1970
cache = {}
def get(s):
    if s not in cache: cache[s] = np.load(f'{CACHE}/{s}.npz')['max'].astype(float)
    return cache[s]
def stats(x):
    ok = np.isfinite(x)
    if ok.sum() < 365: return None
    am = [np.max(x[(years == y) & ok]) for y in np.unique(years) if ((years == y) & ok).sum() >= 250]
    return np.quantile(x[ok], 0.975), np.quantile(x[ok], 0.99), (np.mean(am) if am else np.nan)
def pct(a): a = np.asarray(a, float); a = a[np.isfinite(a)]; return (np.percentile(a, [10, 50, 90]) if len(a) else [np.nan]*3)

print('A. Station averaging: ratio of the averaged series to the mean of its individual stations (1980-2014, daily maxima)')
print(f"{'model':15s} {'cells':>6s} {'multi':>6s} {'share':>6s} {'stn/cell':>8s} | {'q97.5 ratio p10/50/90':>24s} | {'q99 ratio p10/50/90':>24s} | {'annual-max ratio p10/50/90':>28s}")
for model, mem in MODELS:
    info = pickle.load(open(f'{R}/cellinfo/mapping_factors_multiplicative_{model}_{mem}_max_cellinfo.pkl', 'rb'))
    kind, stn = info['kind'], info['stations']
    n_cal = int((kind != '').sum()); multi = np.argwhere(kind == 'multi')
    r = {0: [], 1: [], 2: []}; ns = []
    for i, j in multi:
        ids = [s for s in stn[i, j] if np.isfinite(get(s)).any()]
        if len(ids) < 2: continue
        ns.append(len(ids))
        avg = np.nanmean(np.vstack([get(s) for s in ids]), axis=0)
        sa = stats(avg); ss = [stats(get(s)) for s in ids]; ss = [s for s in ss if s is not None]
        if sa is None or not ss: continue
        for k in range(3): r[k].append(sa[k] / np.nanmean([s[k] for s in ss]))
    f = lambda k: '/'.join(f'{v:.3f}' for v in pct(r[k]))
    print(f'{model:15s} {n_cal:6d} {len(multi):6d} {100*len(multi)/max(n_cal,1):5.0f}% {np.mean(ns) if ns else 0:8.1f} | {f(0):>24s} | {f(1):>24s} | {f(2):>28s}')

print('\nB. Adjustment function, daily-max filled mapping factors')
print(f"{'model':15s} {'cell type':14s} {'cells':>6s} | {'any step-drop (af[k+1]<af[k])':>30s} | {'largest drop per cell % p50/p90/max':>38s} | {'hist_q*af non-increasing':>25s}")
for model, mem in MODELS:
    fm = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_filled_{model}_{mem}_max.pkl', 'rb'))
    ct = xr.open_dataset(f'{R}/cell_masks/WELDER2_cell_type_mask_{model}.nc').cell_type.values
    for code, name in ((1, 'station'), (2, 'interpolated')):
        n = 0; anydrop = 0; drops = []; nonmono = 0
        for i, j in np.argwhere(ct == code):
            ds = fm[i][j]
            if isinstance(ds, int): continue
            af = np.asarray(ds['af'].values).reshape(-1); hq = np.asarray(ds['hist_q'].values).reshape(-1)
            af = np.where(af < 0.01, 1.0, af)
            n += 1
            d = np.max(np.maximum(0, 1 - af[1:] / af[:-1])) * 100
            drops.append(d); anydrop += d > 0
            nonmono += bool(np.any(np.diff(hq * af) < 0))
        if n:
            p = np.percentile(drops, [50, 90, 100])
            print(f'{model:15s} {name:14s} {n:6d} | {100*anydrop/n:29.0f}% | {p[0]:12.1f} /{p[1]:6.1f} /{p[2]:6.1f}       | {100*nonmono/n:24.1f}%')
