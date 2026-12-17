"""Summarize the withheld-cell gap-fill test (HadISD_gapfill_withheld.py output). Exceedance metrics scored only where >=10 observed exceedance days."""
import numpy as np, pandas as pd
D = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/gapfill_test/results/'
F = {'AWI-CM-1-1-MR': 'gapfill_eval_AWI-CM-1-1-MR_r1i1p1f1_max.csv', 'EC-Earth3': 'gapfill_eval_EC-Earth3_r4i1p1f1_max.csv'}
KEY = ['scheme', 'fold', 'i', 'j']
M = ['q0.5', 'q0.99', 'annual_max_mean', 'exc_15mph', 'exc_25mph', 'exc_35mph', 'exc_45mph']
for model, f in F.items():
    d = pd.read_csv(D + f)
    for scheme in ('random', 'blocked'):
        s = d[d.scheme == scheme]
        n_out = (s.version == 'outside_hull').sum()
        ncell = s[(s.version == 'raw') & (s.metric == 'q0.99')].shape[0]
        w = s[s.version.isin(['raw', 'interp', 'station'])].pivot_table(index=KEY + ['metric'], columns='version', values='bias').reset_index()
        nobs = s[(s.version == 'raw') & s.metric.str.startswith('nobsexc_')][KEY + ['metric', 'obs']].copy()
        nobs['metric'] = nobs.metric.str.replace('nobsexc_', 'exc_'); nobs = nobs.rename(columns={'obs': 'nexc'})
        w = w.merge(nobs, on=KEY + ['metric'], how='left')
        print(f'=== {model} | {scheme}: {ncell} withheld cell-folds evaluated, {n_out} outside hull (not fillable)')
        print(f"{'metric':16s}{'n':>6s} | median bias  raw / interp / station | median |bias| raw / interp / station | interp closer than raw")
        for m in M:
            x = w[w.metric == m].dropna(subset=['raw', 'interp', 'station'])
            if m.startswith('exc_'): x = x[x.nexc >= 10]
            if len(x) == 0: print(f'{m:16s}{0:6d} | not evaluable'); continue
            print(f"{m:16s}{len(x):6d} | {x.raw.median():7.2f} /{x.interp.median():7.2f} /{x.station.median():7.2f}   | {x.raw.abs().median():7.2f} /{x.interp.abs().median():7.2f} /{x.station.abs().median():7.2f}   | {100*np.mean(x.interp.abs() < x.raw.abs()):5.0f}%")
        print()
