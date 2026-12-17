"""Relative change (2041-2060 vs 1994-2014, SSP3-7.0) in daily-max wind speed QUANTILES and mean annual maximum for raw, EQM (product) and QDM, per cell, summarised across
station-calibrated cells. QDM preserves the model's relative quantile change by construction; EQM may not. Usage (xsdbaConda): python qdm_quantiles.py MODEL MEMBER"""
import sys, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
from scipy.stats import rankdata
from HadISD_cv_evaluate import clamp_af
R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'; D = f'{R}/corrected_windspeeds_max'
model, member = sys.argv[1], sys.argv[2]
mp = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
present = lambda x: not (isinstance(x, int) and x == 0)
ld = lambda kind, w: xr.open_dataset(f'{D}/WELDER2_global_{model}_{member}_windspeed_{kind}_ssp370_{w}.nc')
rh, rf = ld('unadjusted', 'historical'), ld('unadjusted', 'calendar_2041_2060')
ah, af_ = ld('adjusted', 'historical').windspeed.values, ld('adjusted', 'calendar_2041_2060').windspeed.values
xh, xf = rh.windspeed.values, rf.windspeed.values
yrh, yrf = rh.time.dt.year.values, rf.time.dt.year.values
def qdm(x, ds):
    a = clamp_af(ds)['af'].values[0]; q = ds['quantiles'].values; t = rankdata(x, method='average') / x.size
    return x * a[np.abs(t[:, None] - q[None, :]).argmin(axis=1)]
def stats(x, yr):
    am = np.mean([x[yr == y].max() for y in np.unique(yr)])
    return np.array([np.quantile(x, 0.5), np.quantile(x, 0.9), np.quantile(x, 0.99), am])
lat, lon = rf.latitude.values, rf.longitude.values
cells = [(i, j) for i in range(len(lat)) for j in range(len(lon)) if present(mp[i][j])]
rel = {k: np.zeros((len(cells), 4)) for k in ('raw', 'EQM', 'QDM')}
for n, (i, j) in enumerate(cells):
    ds = mp[i][j]; h, f = xh[:, i, j], xf[:, i, j]
    sets = {'raw': (h, f), 'EQM': (ah[:, i, j], af_[:, i, j]), 'QDM': (qdm(h, ds), qdm(f, ds))}
    for k, (a, b) in sets.items():
        rel[k][n] = 100 * (stats(b, yrf) / stats(a, yrh) - 1)
names = ['50th pct', '90th pct', '99th pct', 'mean annual max']
print(f'##### {model} {member}: {len(cells)} cells; median across cells of the relative change (%) in daily-max wind speed, 2041-2060 vs 1994-2014')
print(f"{'statistic':>16s} {'raw':>8s} {'EQM':>8s} {'QDM':>8s} | median |EQM - raw| (% points)  median |QDM - raw|")
for k, nme in enumerate(names):
    print(f"{nme:>16s} {np.median(rel['raw'][:, k]):8.2f} {np.median(rel['EQM'][:, k]):8.2f} {np.median(rel['QDM'][:, k]):8.2f} | {np.median(np.abs(rel['EQM'][:, k] - rel['raw'][:, k])):26.2f} {np.median(np.abs(rel['QDM'][:, k] - rel['raw'][:, k])):20.2f}")
