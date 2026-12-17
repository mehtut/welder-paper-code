"""Head-to-head: out-of-sample (cv) skill of EQM trained on sfcWindmax vs on |daily-mean (uas,vas)| speed, same members/folds/cells.
Usage: python swm_vs_uasvas_cv.py  (reads rerun_2026-11/{sfcwindmax_test/cv_results, cv_results}). Support: >=10 observed exceedance days (as HadISD_cv_summarize)."""
import numpy as np, pandas as pd
S = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/'
MEM = {'AWI-CM-1-1-MR':'r1i1p1f1','BCC-CSM2-MR':'r1i1p1f1','CNRM-CM6-1':'r1i1p1f2','CNRM-ESM2-1':'r1i1p1f2','INM-CM4-8':'r1i1p1f1','INM-CM5-0':'r1i1p1f1','IPSL-CM6A-LR':'r1i1p1f1'}
KEY = ['fold','i','j','metric']
METRICS = ['q0.5','q0.9','q0.99','annual_max_mean','exc_25mph','exc_35mph','exc_45mph']
def wide(path):
    d = pd.read_csv(path); w = d.pivot_table(index=KEY, columns='version', values='bias')
    obs = d[d.version=='raw'].set_index(KEY)['obs']; w = w.join(obs.rename('obs')).reset_index()
    n = w[w.metric.str.startswith('nobsexc_')][KEY[:3]+['metric','obs']].copy(); n['metric'] = n.metric.str.replace('nobsexc_','exc_'); n = n.rename(columns={'obs':'nexc'})
    return w[~w.metric.str.startswith('nobsexc_') & (w.metric!='n_valid_days')].merge(n, on=KEY[:3]+['metric'], how='left')
rows = []
for m, e in MEM.items():
    a = wide(f'{S}cv_results/cv_eval_{m}_{e}_max.csv'); b = wide(f'{S}sfcwindmax_test/cv_results/cv_eval_{m}_{e}_max_sfcwindmax.csv')
    j = a.merge(b, on=KEY, suffixes=('_uv','_sw'))
    for k in METRICS:
        d = j[j.metric==k].dropna(subset=['cv_uv','cv_sw','raw_uv','raw_sw'])
        if k.startswith('exc_'): d = d[d.nexc_uv >= 10]
        if len(d)==0: continue
        rows.append(dict(model=m, metric=k, n=len(d), raw_uv=d.raw_uv.median(), cv_uv=d.cv_uv.median(), raw_sw=d.raw_sw.median(), cv_sw=d.cv_sw.median(),
                         abs_uv=d.cv_uv.abs().median(), abs_sw=d.cv_sw.abs().median(), sw_better=100*np.mean(d.cv_sw.abs() < d.cv_uv.abs()),
                         cv_vs_raw_uv=100*np.mean(d.cv_uv.abs() < d.raw_uv.abs()), cv_vs_raw_sw=100*np.mean(d.cv_sw.abs() < d.raw_sw.abs())))
r = pd.DataFrame(rows); pd.set_option('display.width',200); pd.set_option('display.float_format', lambda x: f'{x:.2f}')
print('Per metric, pooled over models (median of per-model medians; sw_better = mean % of cells where sfcWindmax-EQM |cv bias| < uas/vas-EQM |cv bias|)')
print(r.groupby('metric', sort=False)[['n','raw_uv','cv_uv','raw_sw','cv_sw','abs_uv','abs_sw','sw_better','cv_vs_raw_uv','cv_vs_raw_sw']].agg({'n':'sum','raw_uv':'median','cv_uv':'median','raw_sw':'median','cv_sw':'median','abs_uv':'median','abs_sw':'median','sw_better':'mean','cv_vs_raw_uv':'mean','cv_vs_raw_sw':'mean'}))
print(); print('Per model, key metrics:'); print(r[r.metric.isin(['q0.99','annual_max_mean','exc_25mph','exc_45mph'])][['model','metric','n','raw_uv','cv_uv','raw_sw','cv_sw','abs_uv','abs_sw','sw_better']].to_string(index=False))
