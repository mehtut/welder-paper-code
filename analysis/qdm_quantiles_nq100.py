"""Same as qdm_quantiles.py but EQM and QDM both built from the 100-node mappings (sensitivity_mapping, full-period 1980-2014 training, 100 nodes).
Tests whether EQM still preserves the model's relative change in the 99th percentile / annual maximum when the node grid extends further into the tail.
EQM here = xsdba EmpiricalQuantileMapping (constant extrapolation, nearest node) applied to the uncorrected 1994-2014 and 2041-2060 series; QDM = rank-based, same nodes.
Usage (xsdbaConda): python qdm_quantiles_nq100.py MODEL MEMBER"""
import sys, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
from scipy.stats import rankdata
from HadISD_cv_evaluate import clamp_af, adjust_series
R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'; D = f'{R}/corrected_windspeeds_max'
model, member = sys.argv[1], sys.argv[2]
mp = pickle.load(open(f'{R}/sensitivity_mapping/mapping_factors_multiplicative_{model}_{member}_max_train1980-2014_nq100.pkl', 'rb'))
present = lambda x: not (isinstance(x, int) and x == 0)
ld = lambda w: xr.open_dataset(f'{D}/WELDER2_global_{model}_{member}_windspeed_unadjusted_ssp370_{w}.nc')
rh, rf = ld('historical'), ld('calendar_2041_2060')
xh, xf = rh.windspeed.values, rf.windspeed.values
yrh, yrf = rh.time.dt.year.values, rf.time.dt.year.values
th, tf = rh.time.values, rf.time.values
def qdm(x, ds):
    a = clamp_af(ds)['af'].values[0]; q = ds['quantiles'].values; t = rankdata(x, method='average') / x.size
    return x * a[np.abs(t[:, None] - q[None, :]).argmin(axis=1)]
def stats(x, yr):
    am = np.mean([x[yr == y].max() for y in np.unique(yr)])
    return np.array([np.quantile(x, 0.5), np.quantile(x, 0.9), np.quantile(x, 0.99), am])
lat, lon = rf.latitude.values, rf.longitude.values
cells = [(i, j) for i in range(len(lat)) for j in range(len(lon)) if present(mp[i][j])]
rel = {k: np.zeros((len(cells), 4)) for k in ('raw', 'EQM100', 'QDM100')}
for n, (i, j) in enumerate(cells):
    ds = mp[i][j]; h, f = xh[:, i, j], xf[:, i, j]
    sets = {'raw': (h, f), 'EQM100': (adjust_series(ds, h, th), adjust_series(ds, f, tf)), 'QDM100': (qdm(h, ds), qdm(f, ds))}
    for k, (a, b) in sets.items():
        rel[k][n] = 100 * (stats(b, yrf) / stats(a, yrh) - 1)
names = ['50th pct', '90th pct', '99th pct', 'mean annual max']
print(f'##### {model} {member}: {len(cells)} cells; 100-node mappings; median across cells of the relative change (%) in daily-max wind speed, 2041-2060 vs 1994-2014')
print(f"{'statistic':>16s} {'raw':>8s} {'EQM100':>8s} {'QDM100':>8s} | median |EQM - raw| (% points)  median |QDM - raw|")
for k, nme in enumerate(names):
    print(f"{nme:>16s} {np.median(rel['raw'][:, k]):8.2f} {np.median(rel['EQM100'][:, k]):8.2f} {np.median(rel['QDM100'][:, k]):8.2f} | {np.median(np.abs(rel['EQM100'][:, k] - rel['raw'][:, k])):26.2f} {np.median(np.abs(rel['QDM100'][:, k] - rel['raw'][:, k])):20.2f}")
