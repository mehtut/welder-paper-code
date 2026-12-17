"""West/east (105W = 255E) split of the blocked-CV results (daily-max product, first member, all nine models). Grid = uas grid sliced lat 21-52, lon 233-295 (as num_41)."""
import glob, numpy as np, pandas as pd, xarray as xr
S = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/cv_results/'
M = [('AWI-CM-1-1-MR','r1i1p1f1','AWI'),('BCC-CSM2-MR','r1i1p1f1','BCC'),('CNRM-CM6-1','r1i1p1f2','CNRM-CERFACS'),('CNRM-ESM2-1','r1i1p1f2','CNRM-CERFACS'),
     ('EC-Earth3','r4i1p1f1','EC-Earth-Consortium'),('EC-Earth3-Veg','r4i1p1f1','EC-Earth-Consortium'),('INM-CM4-8','r1i1p1f1','INM'),('INM-CM5-0','r1i1p1f1','INM'),('IPSL-CM6A-LR','r1i1p1f1','IPSL')]
def lonvec(model, inst):
    base = '/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/CMIP' if model.startswith('EC-Earth') else '/global/cfs/cdirs/m3522/cmip6/CMIP6/CMIP'
    f = sorted(glob.glob(f'{base}/{inst}/{model}/historical/*/day/uas/**/*.nc', recursive=True))[0]
    return xr.open_dataset(f).uas.isel(time=0).sel(lat=slice(21, 52), lon=slice(233, 295)).lon.values
KEY = ['fold','i','j']; MET = ['q0.99','annual_max_mean','exc_25mph','exc_35mph']; rows = []
for m, e, inst in M:
    lon = lonvec(m, inst); d = pd.read_csv(f'{S}cv_eval_{m}_{e}_max.csv')
    w = d.pivot_table(index=KEY+['metric'], columns='version', values='bias').reset_index()
    nobs = d[(d.version=='raw') & d.metric.str.startswith('nobsexc_')][KEY+['metric','obs']].copy()
    nobs['metric'] = nobs.metric.str.replace('nobsexc_','exc_'); w = w.merge(nobs.rename(columns={'obs':'nexc'}), on=KEY+['metric'], how='left')
    w['west'] = lon[w.j.values] < 255
    for k in MET:
        x = w[w.metric==k].dropna(subset=['raw','cv'])
        if k.startswith('exc_'): x = x[x.nexc>=10]
        for reg, g in (('west', x[x.west]), ('east', x[~x.west])):
            if len(g) >= 5: rows.append(dict(model=m, metric=k, region=reg, n=len(g), raw=g.raw.median(), cv=g.cv.median(), abs_cv=g.cv.abs().median(), better=100*np.mean(g.cv.abs()<g.raw.abs())))
r = pd.DataFrame(rows); pd.set_option('display.width',200); pd.set_option('display.float_format', lambda v: f'{v:.2f}')
print('Across the nine models (min-max of per-model medians; better = % of cells where cv |bias| < raw |bias|):')
for k in MET:
    for reg in ('west','east'):
        g = r[(r.metric==k)&(r.region==reg)]
        print(f'  {k:16s}{reg:5s} models={len(g)} cells(sum)={int(g.n.sum()):5d} | raw bias {g.raw.min():6.2f}..{g.raw.max():6.2f} | cv bias {g.cv.min():6.2f}..{g.cv.max():6.2f} | median|cv bias| {g.abs_cv.min():.2f}..{g.abs_cv.max():.2f} | better {g.better.min():.0f}..{g.better.max():.0f}%')
