"""Gap-fill test restricted to LEAK-FREE withheld cells: a withheld cell is 'clean' if none of its stations also serves any cell that stays in the
interpolation (cells outside its fold). Reproduces the folds of HadISD_gapfill_withheld.py (same seed/order). Exceedance scored where >=10 observed days."""
import pickle, numpy as np, pandas as pd
R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/'
NF, BL = 5, 4
def folds_random(n, rng): return rng.permutation(n) % NF
def folds_blocked(ij, rng):
    bid = (ij[:, 0] // BL) * 1000 + (ij[:, 1] // BL); ub = np.unique(bid)
    fb = dict(zip(ub, rng.permutation(len(ub)) % NF)); return np.array([fb[b] for b in bid])
KEY = ['scheme', 'fold', 'i', 'j']; MET = ['q0.99', 'annual_max_mean', 'exc_25mph', 'exc_35mph', 'exc_45mph']
for model, mem in (('AWI-CM-1-1-MR', 'r1i1p1f1'), ('EC-Earth3', 'r4i1p1f1')):
    mp = pickle.load(open(f'{R}mapping_factors/mapping_factors_multiplicative_filled_{model}_{mem}_max.pkl', 'rb')) if False else pickle.load(open(f'{R}mapping_factors/mapping_factors_multiplicative_{model}_{mem}_max.pkl', 'rb'))
    info = pickle.load(open(f'{R}cellinfo/mapping_factors_multiplicative_{model}_{mem}_max_cellinfo.pkl', 'rb')); st = info['stations']
    present = np.array([(i, j) for i in range(len(mp)) for j in range(len(mp[0])) if not (isinstance(mp[i][j], int) and mp[i][j] == 0)])
    rng = np.random.default_rng(0); F = {'random': folds_random(len(present), rng), 'blocked': folds_blocked(present, rng)}
    sset = [set(st[i, j]) for i, j in present]
    clean = {}
    for sch, f in F.items():
        for k in range(NF):
            keep = set().union(*[sset[x] for x in np.where(f != k)[0]])
            for x in np.where(f == k)[0]:
                clean[(sch, k, int(present[x][0]), int(present[x][1]))] = sset[x].isdisjoint(keep)
    d = pd.read_csv(f'{R}gapfill_test/results/gapfill_eval_{model}_{mem}_max.csv'); d['fold'] = d['fold'].astype(int)
    d['clean'] = [clean.get((s, f, i, j), np.nan) for s, f, i, j in zip(d.scheme, d.fold, d.i, d.j)]
    for sch in ('random', 'blocked'):
        s = d[(d.scheme == sch) & d.version.isin(['raw', 'interp', 'station'])]
        w = s.pivot_table(index=KEY + ['clean'], columns='version', values='bias').reset_index()
        nobs = d[(d.scheme == sch) & (d.version == 'raw') & d.metric.str.startswith('nobsexc_')][KEY + ['metric', 'obs']].copy()
        nobs['metric'] = nobs.metric.str.replace('nobsexc_', 'exc_'); nobs = nobs.rename(columns={'obs': 'nexc'})
        ww = s.pivot_table(index=KEY + ['metric', 'clean'], columns='version', values='bias').reset_index().merge(nobs, on=KEY + ['metric'], how='left')
        tot = ww[ww.metric == 'q0.99']; nc = int((tot.clean == True).sum())
        print(f'=== {model} | {sch}: {len(tot)} evaluated withheld cell-folds, {nc} clean ({100*nc/len(tot):.0f}%)')
        for lab, sub in (('ALL', ww), ('CLEAN only', ww[ww.clean == True])):
            out = []
            for m in MET:
                x = sub[sub.metric == m].dropna(subset=['raw', 'interp', 'station'])
                if m.startswith('exc_'): x = x[x.nexc >= 10]
                if len(x) < 5: out.append(f'{m}: n={len(x)}'); continue
                out.append(f'{m}: n={len(x)} |bias| raw {x.raw.abs().median():.2f} interp {x.interp.abs().median():.2f} stn {x.station.abs().median():.2f} better {100*np.mean(x.interp.abs()<x.raw.abs()):.0f}%')
            print(f'  {lab}:'); [print('     ' + o) for o in out]
        print()
