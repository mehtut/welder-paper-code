"""Tail diagnostics (upper tail).

For one member per model (daily-maximum product, SSP3-7.0 files), in the station-calibrated grid cells only, and for two windows
(1994-2014 reference period and the direct 2041-2060 window):
  A. share of days on which the RAW model wind speed exceeds the top calibration node (hist_q at q = 0.975 of the 1980-2014 training period) and
     the highest raw value of the whole 1980-2014 training period ("historical model maximum");
  B. for thresholds of 25..85 mph: the share of the corrected exceedance days (cell-days) that come from days whose raw value was beyond the
     top node, i.e. from the extrapolated part of the adjustment.
Usage (xsdbaConda): python tail_diagnostics.py MODEL MEMBER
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

# calibration range and historical maximum (1980-2014 training period)
raw_map = pickle.load(open(f'{R}/mapping_factors/mapping_factors_multiplicative_{model}_{member}_max.pkl', 'rb'))
n_lat, n_lon = len(raw_map), len(raw_map[0])
cal = np.zeros((n_lat, n_lon), bool); top = np.full((n_lat, n_lon), np.nan)
for i in range(n_lat):
    for j in range(n_lon):
        if not (isinstance(raw_map[i][j], int) and raw_map[i][j] == 0):
            cal[i, j] = True; top[i, j] = float(raw_map[i][j]['hist_q'].values[0, -1])
fd_ = H.get_cmip6_files(hist_base_dir=V.EC_HIST_BASE if ec else V.HIST_BASE, scenario_base_dir=V.EC_SCEN_BASE if ec else V.SCEN_BASE,
                        institution=V.INSTITUTION[model], model=model, experiment='ssp370')
u, _, _ = H.load_cmip6_data(fd_[member]['historical']['uas'], 'uas', 1980, 2014)
v, _, _ = H.load_cmip6_data(fd_[member]['historical']['vas'], 'vas', 1980, 2014)
if u.time.size != v.time.size:
    raise RuntimeError('uas/vas day counts differ')
hist_max = np.sqrt(np.square(u) + np.square(v)).max('time').values
print(f'##### {model} {member}: {cal.sum()} station-calibrated cells; median top-node value {np.nanmedian(top):.2f} m/s '
      f'({np.nanmedian(top)/MPH:.1f} mph); median historical (1980-2014) model max {np.nanmedian(hist_max[cal]):.2f} m/s ({np.nanmedian(hist_max[cal])/MPH:.1f} mph)')

def load(kind, window):
    p = f'{R}/corrected_windspeeds_max/WELDER2_global_{model}_{member}_windspeed_{kind}_ssp370_{window}.nc'
    return xr.open_dataset(p).windspeed.values

for label, window in (('reference 1994-2014', 'historical'), ('direct 2041-2060', 'calendar_2041_2060')):
    raw, adj = load('unadjusted', window), load('adjusted', window)
    nt = raw.shape[0]
    beyond_top = (raw > top[None]) & cal[None]
    beyond_max = (raw > hist_max[None]) & cal[None]
    print(f'\n  window {label} ({nt} days)')
    print(f'    raw wind above the top calibration node: {100*beyond_top.sum()/(cal.sum()*nt):.2f}% of cell-days (2.5% expected by construction in the training period)')
    print(f'    raw wind above the 1980-2014 historical model maximum: {100*beyond_max.sum()/(cal.sum()*nt):.3f}% of cell-days; cells with at least one such day: {100*(beyond_max.any(axis=0)&cal).sum()/cal.sum():.0f}%')
    print(f"    {'threshold':>10s} {'corrected exceedance cell-days':>32s} {'from days beyond top node':>27s} {'share':>8s}")
    for t in THR:
        exc = (adj > t * MPH) & cal[None]
        n = int(exc.sum()); nb = int((exc & beyond_top).sum())
        print(f'    {t:7d} mph {n:32d} {nb:27d} {(100*nb/n if n else float("nan")):7.1f}%')
