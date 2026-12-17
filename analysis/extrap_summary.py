"""Summarize the above-top-node extrapolation test (HadISD_cv_extrap_evaluate.py). Support: >=10 observed exceedance days."""
import numpy as np, pandas as pd, glob
KEY = ['fold','i','j']
for f in sorted(glob.glob('/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/extrap_test/cv_results/cv_eval_extrap_*_max.csv')):
    d = pd.read_csv(f); print('===', f.split('cv_eval_extrap_')[1]); print('versions:', sorted(d.version.unique()))
    w = d.pivot_table(index=KEY+['metric'], columns='version', values='bias').reset_index()
    nobs = d[(d.version=='raw') & d.metric.str.startswith('nobsexc_')][KEY+['metric','obs']].copy()
    nobs['metric'] = nobs.metric.str.replace('nobsexc_','exc_'); nobs = nobs.rename(columns={'obs':'nexc'})
    w = w.merge(nobs, on=KEY+['metric'], how='left')
    V = [v for v in ['raw','const','additive','nocorr'] if v in w.columns]
    print(f"{'metric':16s}{'n':>6s} | median bias: " + ' '.join(f'{v:>9s}' for v in V) + ' | median |bias|: ' + ' '.join(f'{v:>9s}' for v in V))
    for m in ['q0.9','q0.99','annual_max_mean','exc_25mph','exc_35mph','exc_40mph','exc_45mph','exc_50mph']:
        x = w[w.metric==m].dropna(subset=V)
        if m.startswith('exc_'): x = x[x.nexc>=10]
        if len(x)==0: print(f'{m:16s}{0:6d} | not evaluable'); continue
        print(f'{m:16s}{len(x):6d} |              ' + ' '.join(f'{x[v].median():9.2f}' for v in V) + ' |                 ' + ' '.join(f'{x[v].abs().median():9.2f}' for v in V))
    # share of cells where each alternative has smaller |bias| than const
    for m in ['annual_max_mean','exc_25mph','exc_45mph']:
        x = w[w.metric==m].dropna(subset=V)
        if m.startswith('exc_'): x = x[x.nexc>=10]
        if len(x) and 'const' in V:
            print(f'  {m}: share of cells with smaller |bias| than const -> ' + ', '.join(f'{v} {100*np.mean(x[v].abs()<x.const.abs()):.0f}%' for v in V if v not in ('const','raw')))
    # west/east split on annual max and 25mph
    if 'lon_e' in d.columns or 'lon' in d.columns: pass
