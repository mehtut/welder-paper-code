"""Piece 1 of the numbers register: Section 4.1 mapping-factor statistics.
Usage: python num_41_mapping_factors.py {old|new} {filled|raw} {mean|median}
Computes, per paper model (Fig. 3 member, avg-mode pickles, median node idx 9), the regional mean/median AF west and east of 105W,
then the counts quoted in Section 4.1. Run on 'old' first to check it reproduces the paper (BCC west/east mean AF = 0.79/0.91)."""
import sys, glob, pickle
sys.dont_write_bytecode = True
import numpy as np, xarray as xr

MODELS = [('AWI-CM-1-1-MR','r1i1p1f1','AWI'), ('BCC-CSM2-MR','r1i1p1f1','BCC'), ('CNRM-CM6-1','r1i1p1f2','CNRM-CERFACS'),
          ('CNRM-ESM2-1','r1i1p1f2','CNRM-CERFACS'), ('EC-Earth3','r4i1p1f1','EC-Earth-Consortium'),
          ('EC-Earth3-Veg','r4i1p1f1','EC-Earth-Consortium'), ('INM-CM4-8','r1i1p1f1','INM'), ('INM-CM5-0','r1i1p1f1','INM'),
          ('IPSL-CM6A-LR','r1i1p1f1','IPSL')]
OLD = '/global/u2/e/ebercosh/Python/WELDER/'
NEW = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/mapping_factors/'
MID = 9  # median node (q=0.475)


def grid(model, inst):
    base = ('/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/CMIP' if model.startswith('EC-Earth')
            else '/global/cfs/projectdirs/m3522/cmip6/CMIP6/CMIP')
    f = sorted(glob.glob(f'{base}/{inst}/{model}/historical/*/day/uas/**/*.nc', recursive=True))[0]
    g = xr.open_dataset(f).uas.isel(time=0).sel(lat=slice(21, 52), lon=slice(233, 295))
    return g.lat.values, g.lon.values


def af_maps(path, node=MID):
    d = pickle.load(open(path, 'rb')); n, m = len(d), len(d[0]); a = np.full((n, m), np.nan)
    for i in range(n):
        for j in range(m):
            if not (isinstance(d[i][j], int) and d[i][j] == 0):
                a[i, j] = float(d[i][j]['af'].values[0, node])
    return a


def stats(which, kind, agg):
    base = OLD if which == 'old' else NEW
    out = {}
    for model, ens, inst in MODELS:
        lat, lon = grid(model, inst)
        p = f"{base}mapping_factors_multiplicative_{'filled_' if kind == 'filled' else ''}{model}_{ens}.pkl"
        a = af_maps(p); west = (lon - 360.0 < -105.0)[None, :] & np.isfinite(a); east = (lon - 360.0 >= -105.0)[None, :] & np.isfinite(a)
        f = np.nanmean if agg == 'mean' else np.nanmedian
        w, e = f(a[west]), f(a[east])
        out[model] = dict(west=w, east=e, west_gt1=w > 1, east_lt1=e < 1, smaller_east=abs(e - 1) < abs(w - 1))
    return out


if __name__ == '__main__':
    which, kind, agg = sys.argv[1:4]
    s = stats(which, kind, agg)
    for m, v in s.items():
        print(f"{m:15s} west {v['west']:.3f}  east {v['east']:.3f}  west>1 {v['west_gt1']}  east<1 {v['east_lt1']}  |east-1|<|west-1| {v['smaller_east']}")
    print(f"west>1 in {sum(v['west_gt1'] for v in s.values())}/9; east<1 in {sum(v['east_lt1'] for v in s.values())}/9; "
          f"full sign flip in {sum(v['west_gt1'] and v['east_lt1'] for v in s.values())}/9; smaller correction east than west in {sum(v['smaller_east'] for v in s.values())}/9")
