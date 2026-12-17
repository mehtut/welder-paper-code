"""Does the non-monotone interpolation of factors matter?  (read-only, login-node sized.)

For the INTERPOLATED cells of a model (cell_type == 2 in the cell masks) compare two ways of filling them from the station-trained, PRE-CLAMP mapping:
  current : interpolate af and hist_q separately (as fill_mapping_factors.py does), then reset af < 0.01 to 1.0           [replication of the product]
  alt     : interpolate hist_q and the observed quantile obs_q = af*hist_q, set af = obs_q/hist_q, then reset af < 0.01 to 1.0
            (obs_q and hist_q are each non-decreasing across nodes, and so is any weighted average of such sequences)
Checks: (1) 'current' reproduces the product's filled mapping at these cells; (2) applying 'current' to the saved UNCORRECTED 1994-2014 series reproduces the
product's saved corrected series; (3) where (node index) the node values hist_q*af decrease with quantile; (4) how much exceedance days (15-45 mph),
the 99th percentile and the mean annual maximum change when 'alt' replaces 'current'.
Usage (xsdbaConda): python monofix_test.py MODEL MEMBER PRECLAMP_DIR
"""
import sys, os, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
from scipy.interpolate import griddata
import HadISD_cv_evaluate as E

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
MPH = 0.44704
model, member, pre = sys.argv[1], sys.argv[2], sys.argv[3]
T = pickle.load(open(f'{R}/{pre}/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
F = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_filled_{model}_{member}_max.pkl', 'rb'))
ct = xr.open_dataset(f'{R}/cell_masks/WELDER2_cell_type_mask_{model}.nc').cell_type.values
present = np.array([(i, j) for i in range(len(T)) for j in range(len(T[0])) if not (isinstance(T[i][j], int) and T[i][j] == 0)])
tgt = np.argwhere(ct == 2)
tpl = T[present[0][0]][present[0][1]]
AF = np.array([np.asarray(T[i][j]['af'].values).reshape(-1) for i, j in present])
HQ = np.array([np.asarray(T[i][j]['hist_q'].values).reshape(-1) for i, j in present]).astype(float)
OQ = AF * HQ
ip = lambda V: griddata(present.astype(float), V, tgt.astype(float), method='linear')
af_c, hq_c = ip(AF), ip(HQ)
oq_a, hq_a = ip(OQ), hq_c
ok = ~np.isnan(af_c[:, 0])
af_a = np.where(hq_a > 0, oq_a / np.where(hq_a > 0, hq_a, 1), 1.0)
rs = lambda a: np.where(a < 0.01, 1.0, a)
af_c, af_a = rs(af_c), rs(af_a)
print(f'##### {model} {member}: {len(tgt)} interpolated cells ({ok.sum()} inside the hull)')

# (1) replication of the product's filled mapping
d = max(np.abs(np.asarray(F[i][j]['af'].values).reshape(-1)[:] - af_c[k]).max() for k, (i, j) in enumerate(tgt) if ok[k])
print(f'(1) max |af(product filled) - af(replicated current)| over interpolated cells: {d:.2e}')

# (3) where do node values decrease?
def viol(af, hq):
    dd = np.diff(hq * af, axis=1) < -1e-6
    return dd
vc, va = viol(af_c, hq_c), viol(af_a, hq_a)
print(f'(3) cells with node values decreasing with quantile: current {vc.any(axis=1).sum()}/{len(tgt)}, alt {va.any(axis=1).sum()}/{len(tgt)}')
if vc.any():
    nodes = np.where(vc.any(axis=0))[0]
    print('    node boundaries (k -> k+1) where current decreases (count of cells):', {int(k): int(vc[:, k].sum()) for k in nodes})
    print(f'    median hist_q at the violating boundaries (m/s): {np.median([hq_c[c, k] for c in range(len(tgt)) for k in np.where(vc[c])[0]]):.2f}  (top node ~ {np.median(hq_c[:, -1]):.2f} m/s)')

# (2), (4) apply both to the saved uncorrected series
raw = xr.open_dataset(f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_unadjusted_ssp370_historical.nc')
prod = xr.open_dataset(f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_adjusted_ssp370_historical.nc').windspeed.values
rv = raw.windspeed.values; tm = raw.time.values; nt = rv.shape[0]
def make(af, hq):
    return xr.Dataset({'af': (('group', 'quantiles'), af.reshape(1, -1).astype('float64')), 'hist_q': (('group', 'quantiles'), hq.reshape(1, -1).astype('float32'))},
                      coords={'group': tpl.coords['group'], 'quantiles': tpl.coords['quantiles']}, attrs=dict(tpl.attrs))
THR = [15, 25, 35, 45]
res = []; chk = 0.0
for k, (i, j) in enumerate(tgt):
    if not ok[k]: continue
    x = rv[:, i, j]
    xc = E.adjust_series(make(af_c[k], hq_c[k]), x, tm); xa = E.adjust_series(make(af_a[k], hq_a[k]), x, tm)
    chk = max(chk, float(np.nanmax(np.abs(xc - prod[:, i, j]))))
    row = {'cell': k, 'viol': bool(vc[k].any())}
    for t in THR:
        row[f'exc{t}_c'] = (xc > t * MPH).sum() * 365.0 / nt; row[f'exc{t}_a'] = (xa > t * MPH).sum() * 365.0 / nt
    row['q99_c'], row['q99_a'] = np.quantile(xc, 0.99), np.quantile(xa, 0.99)
    row['amax_c'], row['amax_a'] = xc.max(), xa.max()
    res.append(row)
print(f'(2) max |current (recomputed) - product corrected series| over interpolated cells: {chk:.2e} m/s')
import pandas as pd
df = pd.DataFrame(res)
for lab, sub in (('all interpolated cells', df), ('cells with non-monotone node values (current)', df[df.viol])):
    if len(sub) == 0: continue
    print(f'(4) {lab}: n = {len(sub)}')
    for t in THR:
        dd = sub[f'exc{t}_a'] - sub[f'exc{t}_c']
        tot = sub[f'exc{t}_c'].sum()
        print(f'     exceedance days/yr at {t} mph: mean current {sub[f"exc{t}_c"].mean():7.2f}; alt - current: median {dd.median():+.3f}, p90 |.| {dd.abs().quantile(0.9):.3f}, max |.| {dd.abs().max():.3f}; total change {100*dd.sum()/tot if tot else float("nan"):+.2f}%')
    d99 = sub.q99_a - sub.q99_c; dam = sub.amax_a - sub.amax_c
    print(f'     99th percentile (m/s): alt - current median {d99.median():+.3f}, max |.| {d99.abs().max():.3f};   maximum (m/s): median {dam.median():+.3f}, max |.| {dam.abs().max():.3f}')
