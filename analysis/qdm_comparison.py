"""QDM vs EQM: how much does the bias-adjustment method alter the projected change?

For one member per model (daily-maximum product, SSP3-7.0), in station-calibrated cells, compares the change in exceedance days per year between the
1994-2014 reference window and the direct 2041-2060 window for:
    raw   uncorrected model wind speed
    EQM   the released product (read from the corrected files)
    QDM   multiplicative quantile delta mapping, built from the SAME training data and nodes: each value's factor is taken at its rank within the
          window being adjusted (rank/n, nearest node, constant extrapolation, near-zero-factor rule applied). Validated against xsdba's
          QuantileDeltaMapping trained from scratch on the hotspot cell: identical on 99.8-99.9% of days.
Usage (xsdbaConda): python qdm_comparison.py MODEL MEMBER
"""
import sys, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
from scipy.stats import rankdata
from HadISD_cv_evaluate import clamp_af

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'; D = f'{R}/corrected_windspeeds_max'
MPH = 0.44704; THR = [15, 25, 35, 45, 55, 65]
model, member = sys.argv[1], sys.argv[2]
mp = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
present = lambda x: not (isinstance(x, int) and x == 0)

def load(kind, window):
    return xr.open_dataset(f'{D}/WELDER2_global_{model}_{member}_windspeed_{kind}_ssp370_{window}.nc')

raw_h, raw_f = load('unadjusted', 'historical'), load('unadjusted', 'calendar_2041_2060')
adj_h, adj_f = load('adjusted', 'historical').windspeed.values, load('adjusted', 'calendar_2041_2060').windspeed.values
lat, lon = raw_f.latitude.values, raw_f.longitude.values
xh, xf = raw_h.windspeed.values, raw_f.windspeed.values
yh, yf = xh.shape[0] / 365.0, xf.shape[0] / 365.0

def qdm(x, ds):
    af = clamp_af(ds)['af'].values[0]; q = ds['quantiles'].values
    tau = rankdata(x, method='average') / x.size
    return x * af[np.abs(tau[:, None] - q[None, :]).argmin(axis=1)]

def counts(x, years):
    return np.array([(x > t * MPH).sum() / years for t in THR])

cells = [(i, j) for i in range(len(lat)) for j in range(len(lon)) if present(mp[i][j])]
chg = {k: np.zeros((len(cells), len(THR))) for k in ('raw', 'EQM', 'QDM')}
ref = {k: np.zeros((len(cells), len(THR))) for k in ('raw', 'EQM', 'QDM')}
for n, (i, j) in enumerate(cells):
    ds = mp[i][j]
    rh, rf = xh[:, i, j], xf[:, i, j]
    ch = {'raw': counts(rh, yh), 'EQM': counts(adj_h[:, i, j], yh), 'QDM': counts(qdm(rh, ds), yh)}
    cf = {'raw': counts(rf, yf), 'EQM': counts(adj_f[:, i, j], yf), 'QDM': counts(qdm(rf, ds), yf)}
    for k in chg:
        ref[k][n] = ch[k]; chg[k][n] = cf[k] - ch[k]

print(f'##### {model} {member}: {len(cells)} station-calibrated cells; reference 1994-2014 ({yh:.1f} yr) vs direct 2041-2060 ({yf:.1f} yr), SSP3-7.0')
print('Mean change in exceedance days per year across cells (days/yr), and mean |EQM change - QDM change| per cell')
print(f"{'threshold':>10s} {'raw':>8s} {'EQM':>8s} {'QDM':>8s} {'mean|EQM-QDM|':>14s} {'cells where EQM and QDM changes differ in sign (of cells with a change)':>70s}")
for k, t in enumerate(THR):
    e, d = chg['EQM'][:, k], chg['QDM'][:, k]; both = (np.abs(e) > 0.05) | (np.abs(d) > 0.05)
    sign = (np.sign(e) != np.sign(d)) & both
    print(f'{t:7d} mph {chg["raw"][:, k].mean():8.2f} {e.mean():8.2f} {d.mean():8.2f} {np.abs(e - d).mean():14.2f} {100 * sign.sum() / max(both.sum(), 1):69.1f}%')
# hotspot cell (nearest to 41N, 78W)
hi = int(np.argmin(np.abs(lat - 41))); hj = int(np.argmin(np.abs(lon - (360 - 78))))
if (hi, hj) in cells:
    n = cells.index((hi, hj))
    print(f'\nNortheast hotspot cell ({lat[hi]:.1f}N, {lon[hj]-360:.1f}E): days/yr reference -> 2041-2060 (change)')
    for k, t in enumerate(THR):
        if t in (25, 35, 45):
            print(f'  {t} mph: ' + ' | '.join(f'{name} {ref[name][n, k]:6.1f} -> {ref[name][n, k] + chg[name][n, k]:6.1f} ({chg[name][n, k]:+6.1f})' for name in ('raw', 'EQM', 'QDM')))
np.savez(f'qdm_cmp_{model}.npz', cells=np.array(cells), thr=np.array(THR), **{f'chg_{k}': v for k, v in chg.items()}, **{f'ref_{k}': v for k, v in ref.items()})
