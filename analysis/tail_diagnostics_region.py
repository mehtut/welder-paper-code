"""Tail diagnostics split by region.

Same quantities as tail_diagnostics.py (first member per model, daily-maximum product, SSP3-7.0 files, station-calibrated cells only, windows
1994-2014 and direct 2041-2060), reported separately for cells west and east of 105W (the Section 4.4 boundary) and for all cells:
  A. share of cell-days on which the RAW model wind exceeds the top calibration node, and the highest raw value of 1980-2014 (historical model maximum);
  B. for 25..85 mph: the share of the corrected exceedance cell-days that come from days whose raw value was beyond the top node.
Usage (xsdbaConda): python tail_diagnostics_region.py MODEL MEMBER      Output is printed (redirect to tail_region_<model>.log).
Does not modify any existing file.
"""
import sys, os, pickle
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
import HadISD_windspeed_correction as H
import HadISD_windspeed_correction_v2 as V

R = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11'
MPH = 0.44704
THR = [25, 35, 45, 55, 65, 75, 85]
model, member = sys.argv[1], sys.argv[2]
ec = model.startswith('EC-Earth')

raw_map = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
n_lat, n_lon = len(raw_map), len(raw_map[0])
cal = np.zeros((n_lat, n_lon), bool); top = np.full((n_lat, n_lon), np.nan)
for i in range(n_lat):
    for j in range(n_lon):
        if not (isinstance(raw_map[i][j], int) and raw_map[i][j] == 0):
            cal[i, j] = True; top[i, j] = float(raw_map[i][j]['hist_q'].values[0, -1])
fd_ = H.get_cmip6_files(hist_base_dir=V.EC_HIST_BASE if ec else V.HIST_BASE, scenario_base_dir=V.EC_SCEN_BASE if ec else V.SCEN_BASE,
                        institution=V.INSTITUTION[model], model=model, experiment='ssp370')
u, _, lon = H.load_cmip6_data(fd_[member]['historical']['uas'], 'uas', 1980, 2014)
v, _, _ = H.load_cmip6_data(fd_[member]['historical']['vas'], 'vas', 1980, 2014)
if u.time.size != v.time.size:
    raise RuntimeError('uas/vas day counts differ')
hist_max = np.sqrt(np.square(u) + np.square(v)).max('time').values
west_lon = ((np.asarray(lon) - 360.0) < -105.0)[None, :]
regions = {'all cells': cal, 'west of 105W': cal & west_lon, 'east of 105W': cal & ~west_lon}
print(f'##### {model} {member}: ' + ', '.join(f'{k}: {m.sum()} cells' for k, m in regions.items()))

def load(kind, window):
    p = f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_{kind}_ssp370_{window}.nc'
    return xr.open_dataset(p).windspeed.values

for label, window in (('reference 1994-2014', 'historical'), ('direct 2041-2060', 'calendar_2041_2060')):
    raw, adj = load('unadjusted', window), load('adjusted', window)
    nt = raw.shape[0]
    print(f'\n  window {label} ({nt} days)')
    for rname, m in regions.items():
        if m.sum() == 0:
            continue
        beyond_top = (raw > top[None]) & m[None]
        beyond_max = (raw > hist_max[None]) & m[None]
        print(f'   [{rname}] raw above top node: {100*beyond_top.sum()/(m.sum()*nt):.2f}% of cell-days; '
              f'above 1980-2014 model max: {100*beyond_max.sum()/(m.sum()*nt):.3f}% of cell-days, cells with >=1 such day {100*(beyond_max.any(axis=0)&m).sum()/m.sum():.0f}%')
        for t in THR:
            exc = (adj > t * MPH) & m[None]
            n = int(exc.sum()); nb = int((exc & beyond_top).sum())
            print(f'      {t:3d} mph  corrected exceedance cell-days {n:9d}  from days beyond top node {nb:9d}  share {(100*nb/n if n else float("nan")):6.1f}%')
