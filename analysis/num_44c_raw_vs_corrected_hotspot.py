"""Raw (uncorrected) vs corrected change 2050-2004 at the SSP3-7.0 hotspot cell (41N, 78W), per model. Usage (eConda2): python num_44c_raw_vs_corrected_hotspot.py"""
import sys, glob, os, re
sys.dont_write_bytecode = True
sys.path.insert(0, '/global/u2/e/ebercosh/Python/WELDER')
import numpy as np, xarray as xr
import paper_figure_future_change_agreement as F
D = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/corrected_windspeeds_max'
tgt = xr.Dataset({'lat': (['lat'], F.TARGET_LAT), 'lon': (['lon'], F.TARGET_LON)})
pat = re.compile(r'(r\d+i\d+p\d+f\d+)')
def files(variant):
    out = {}
    for f in sorted(glob.glob(f'{D}/WELDER2_global_*_windspeed_{variant}_ssp370.nc')):
        bn = os.path.basename(f); ens = pat.search(bn).group(1)
        m = bn.replace('WELDER2_global_', '').replace(f'_{ens}_windspeed_{variant}_ssp370.nc', ''); out.setdefault(m, []).append(f)
    out.pop('CanESM5', None); return out
c, u = files('corrected'), files('uncorrected')
i = int(np.argmin(np.abs(F.TARGET_LAT - 41))); j = int(np.argmin(np.abs(F.TARGET_LON - (360 - 78))))
print(f'cell: lat {F.TARGET_LAT[i]:.0f}N, lon {F.TARGET_LON[j]-360:.0f}E; 25 mph exceedance days/yr, p50')
print(f"{'model':15s} {'raw 2004':>9s} {'raw 2050':>9s} {'raw chg':>8s} | {'corr 2004':>9s} {'corr 2050':>9s} {'corr chg':>9s}")
for m in sorted(c):
    hc, fc = F.compute_model_change(c[m], tgt); hu, fu = F.compute_model_change(u[m], tgt)
    r = [float(x.values[i, j]) for x in (hu, fu, hc, fc)]
    print(f"{m:15s} {r[0]:9.1f} {r[1]:9.1f} {r[1]-r[0]:+8.1f} | {r[2]:9.1f} {r[3]:9.1f} {r[3]-r[2]:+9.1f}")
