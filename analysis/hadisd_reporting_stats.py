"""Reporting frequency and completeness of the HadISD stations used in the bias correction. Read-only.

For every station that serves at least one grid cell of any of the nine models (union of the cellinfo station lists), over 1980-2014 and using the
HadISD 'windspeeds' variable exactly as the pipeline does (missing -1e30 and QC-flagged -2e30 excluded):
  n_reports, days_with_obs (of 12,784), frac_days, years_ge250 (years with >= 250 valid days), first/last year with data,
  med_dt_h (median interval between consecutive valid reports, hours; overall and for 1980-1996 / 1997-2014), reports_per_day (on days with data).
Usage (xsdbaConda): python hadisd_reporting_stats.py [--limit N] [--procs P]       Writes hadisd_reporting_stats.csv next to this script.
"""
import sys, os, glob, pickle, argparse
sys.dont_write_bytecode = True
import numpy as np
import netCDF4 as nc
from multiprocessing import Pool

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
HF = '/pscratch/sd/e/ebercosh/HadISD/hadisd.3.4.3.2025f_19310101-20250829_{s}.nc'
T0 = np.datetime64('1931-01-01')
H0 = (np.datetime64('1980-01-01') - T0).astype('timedelta64[h]').astype(float)
H1 = (np.datetime64('2015-01-01') - T0).astype('timedelta64[h]').astype(float)
HM = (np.datetime64('1997-01-01') - T0).astype('timedelta64[h]').astype(float)
N_DAYS = 12784

def med_dt(t):
    return float(np.median(np.diff(t))) if len(t) > 2 else np.nan

def one(s):
    try:
        d = nc.Dataset(HF.format(s=s))
        assert d['time'].units.startswith('hours since 1931-01-01'), d['time'].units
        t = np.asarray(d['time'][:], float)
        i = np.where((t >= H0) & (t < H1))[0]
        if len(i) == 0:
            d.close(); return (s, 0, 0, 0.0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        sl = slice(i[0], i[-1] + 1)
        ws = np.ma.filled(d['windspeeds'][sl].astype(float), np.nan); d.close()
        ok = np.isfinite(ws) & (ws > -1e29)
        tv = t[sl][ok]
        if len(tv) == 0:
            return (s, 0, 0, 0.0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        tv = np.unique(tv)
        dayi = np.floor((tv - H0) / 24.0).astype(int)
        days = np.unique(dayi)
        yrs = (np.datetime64('1980-01-01') + days.astype('timedelta64[D]')).astype('datetime64[Y]').astype(int) + 1970
        ge250 = sum(1 for y in np.unique(yrs) if (yrs == y).sum() >= 250)
        return (s, len(tv), len(days), len(days) / N_DAYS, ge250, float(yrs.min()), float(yrs.max()),
                med_dt(tv), med_dt(tv[tv < HM]), med_dt(tv[tv >= HM]), len(tv) / len(days))
    except Exception as e:
        return (s, -1, -1, np.nan, -1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()
    st = set()
    for f in glob.glob(f'{R}/cellinfo/mapping_factors_multiplicative_*_max_cellinfo.pkl'):
        info = pickle.load(open(f, 'rb'))
        for lst in info['stations'].ravel():
            if isinstance(lst, list): st.update(lst)
    st = sorted(st)
    if a.limit: st = st[:a.limit]
    print(f'{len(st)} stations', flush=True)
    with Pool(a.procs) as p:
        rows = p.map(one, st, chunksize=8)
    import pandas as pd
    df = pd.DataFrame(rows, columns=['station', 'n_reports', 'days_with_obs', 'frac_days', 'years_ge250', 'first_year', 'last_year',
                                     'med_dt_h', 'med_dt_h_1980_96', 'med_dt_h_1997_2014', 'reports_per_day'])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hadisd_reporting_stats_test.csv' if a.limit else 'hadisd_reporting_stats.csv')
    df.to_csv(out, index=False)
    print('wrote', out); print(df.describe().T.to_string())
    print('errors:', int((df.n_reports < 0).sum()))
