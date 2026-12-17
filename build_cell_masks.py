"""
build_cell_masks.py

Writes one NetCDF per model that tells a data user, for every grid cell, where the bias correction came from:

    cell_type            0 = outside the CONUS boundary (not corrected; original model wind speed retained)
                         1 = station-calibrated (mapping factors trained directly on HadISD station data)
                         2 = interpolated (mapping factors gap-filled from surrounding station-calibrated cells)
                         3 = inside CONUS but no mapping available (not corrected)   [expected to be empty]
    n_stations           number of HadISD stations whose daily values were averaged for the cell (0 where not station-calibrated)
    n_training_days      number of days used to train the mapping (0 where not station-calibrated)
    nodes_reset_daily_max / nodes_reset_daily_avg
                         number of the 20 quantile nodes whose adjustment factor was below 0.01 and was reset to 1.0 (no correction at that
                         node) -- these are always among the lowest nodes (calm-wind observations)

The grid, station selection and calm-wind pattern are the same for every ensemble member of a model, so the first member is used.

Usage:  python build_cell_masks.py MODEL [MODEL ...]      (needs the rerun mapping-factor, cellinfo and preclamp folders)
"""
import os
import sys
import glob
import pickle
import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.geometry import Point

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction_v2 as V  # noqa: E402

R = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11"
FIRST_MEMBER = {"AWI-CM-1-1-MR": "r1i1p1f1", "BCC-CSM2-MR": "r1i1p1f1", "CNRM-CM6-1": "r1i1p1f2", "CNRM-ESM2-1": "r1i1p1f2",
                "EC-Earth3": "r4i1p1f1", "EC-Earth3-Veg": "r4i1p1f1", "INM-CM4-8": "r1i1p1f1", "INM-CM5-0": "r1i1p1f1", "IPSL-CM6A-LR": "r1i1p1f1"}
present = lambda x: not (isinstance(x, int) and x == 0)


def grid(model):
    ec = model.startswith("EC-Earth")
    base = V.EC_HIST_BASE if ec else V.HIST_BASE
    f = sorted(glob.glob(f"{base}/{V.INSTITUTION[model]}/{model}/historical/*/day/uas/**/*.nc", recursive=True))[0]
    g = xr.open_dataset(f).uas.isel(time=0).sel(lat=slice(21, 52), lon=slice(233, 295))
    return g.lat.values, g.lon.values


def main():
    conus = gpd.read_file(V.CONUS_SHP)
    out_dir = os.path.join(R, "cell_masks"); os.makedirs(out_dir, exist_ok=True)
    for model in sys.argv[1:]:
        ens = FIRST_MEMBER[model]
        lat, lon = grid(model)
        raw = pickle.load(open(f"{R}/mapping_factors/mapping_factors_multiplicative_{model}_{ens}_max.pkl", "rb"))
        fil = pickle.load(open(f"{R}/mapping_factors/mapping_factors_multiplicative_filled_{model}_{ens}_max.pkl", "rb"))
        info = pickle.load(open(f"{R}/cellinfo/mapping_factors_multiplicative_{model}_{ens}_max_cellinfo.pkl", "rb"))
        pre = {m: pickle.load(open(f"{R}/preclamp/mapping_factors_multiplicative_{model}_{ens}{s}.pkl", "rb")) for m, s in (("max", "_max"), ("avg", ""))}
        shp = (len(lat), len(lon))
        ctype = np.zeros(shp, np.int8); nst = np.zeros(shp, np.int16); ndays = np.zeros(shp, np.int32)
        reset = {"max": np.zeros(shp, np.int8), "avg": np.zeros(shp, np.int8)}
        for i in range(shp[0]):
            for j in range(shp[1]):
                inside = conus.contains(Point(lon[j] - 360.0, lat[i])).any()
                if present(raw[i][j]):
                    ctype[i, j] = 1; nst[i, j] = len(info["stations"][i, j]); ndays[i, j] = info["n_train_days"][i, j]
                    for m in ("max", "avg"):
                        if present(pre[m][i][j]):
                            reset[m][i, j] = int((pre[m][i][j]["af"].values[0] < 0.01).sum())
                elif inside:
                    ctype[i, j] = 2 if present(fil[i][j]) else 3
                else:
                    ctype[i, j] = 0
        ds = xr.Dataset(
            {"cell_type": (("lat", "lon"), ctype, {"long_name": "origin of the bias correction in each grid cell",
                                                   "flag_values": np.array([0, 1, 2, 3], np.int8),
                                                   "flag_meanings": "outside_CONUS_not_corrected station_calibrated interpolated inside_CONUS_no_mapping_not_corrected"}),
             "n_stations": (("lat", "lon"), nst, {"long_name": "HadISD stations averaged for the cell (station-calibrated cells only)"}),
             "n_training_days": (("lat", "lon"), ndays, {"long_name": "days used to train the mapping (station-calibrated cells only)"}),
             "nodes_reset_daily_max": (("lat", "lon"), reset["max"], {"long_name": "quantile nodes with adjustment factor < 0.01 reset to 1.0, daily-maximum product"}),
             "nodes_reset_daily_avg": (("lat", "lon"), reset["avg"], {"long_name": "quantile nodes with adjustment factor < 0.01 reset to 1.0, daily-average product"})},
            coords={"lat": lat, "lon": lon},
            attrs={"model": model, "member_used_for_counts": ens, "description": "Cell-type mask for the WELDER bias-corrected CMIP6 wind speed dataset (CONUS)."})
        path = os.path.join(out_dir, f"WELDER2_cell_type_mask_{model}.nc")
        ds.to_netcdf(path)
        c = np.bincount(ctype.ravel(), minlength=4)
        print(f"{model}: outside-CONUS {c[0]}, station-calibrated {c[1]}, interpolated {c[2]}, inside-CONUS-uncorrected {c[3]} -> {path}", flush=True)


if __name__ == "__main__":
    main()
