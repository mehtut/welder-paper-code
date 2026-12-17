"""
HadISD_sfcwindmax_cv_train.py

Sensitivity test: does using the model's own daily-maximum wind (CMIP6 'sfcWindmax')
as the EQM predictor, instead of sqrt(uas^2 + vas^2), change the out-of-sample skill against observed daily maxima?

This is a copy of the training step of HadISD_windspeed_correction_v2.py (same station cache, station-to-grid selection,
nanmean over stations, 20 nodes, multiplicative EQM) with ONE change: the model series is the daily 'sfcWindmax' field.
It imports (and does not modify) the existing pipeline modules and writes ONLY to the sfcwindmax_test directory below.
It is for the blocked temporal cross-validation folds (train 1980-1996 or 1997-2014), mode 'max' only.

Not supported: EC-Earth3 / EC-Earth3-Veg (the Perlmutter mirror holds only scattered years of sfcWindmax; the ESGF download
holds only uas/vas). A completeness check refuses any member whose 1980-2014 series has a missing or partial year.

Usage:  python HadISD_sfcwindmax_cv_train.py MODEL MEMBER Y0 Y1 [--out DIR] [--limit-cells N] [--overwrite]
"""
import os
import sys
import glob
import argparse
import pickle
import warnings
import numpy as np
import xarray as xr
import xsdba
import geopandas as gpd
from shapely.geometry import Point

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction as H  # noqa: E402
import HadISD_windspeed_correction_v2 as V  # noqa: E402

TEST_ROOT = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/sfcwindmax_test"
DEFAULT_OUT = os.path.join(TEST_ROOT, "cv_mapping_factors")
NQ = 20


def find_files(model, member):
    d = os.path.join(V.HIST_BASE, V.INSTITUTION[model], model, "historical", member, "day", "sfcWindmax")
    return sorted(glob.glob(os.path.join(d, "**", "*.nc"), recursive=True))


def load_sfcwindmax(model, member):
    """Daily sfcWindmax, 1980-2014, CONUS box (same subsetting as the uas/vas loader). Refuses incomplete series."""
    if model.startswith("EC-Earth"):
        sys.exit(f"{model}: sfcWindmax is not available for the full 1980-2014 period; excluded from this test.")
    files = find_files(model, member)
    if not files:
        sys.exit(f"No sfcWindmax files for {model} {member}")
    da, lat, lon = H.load_cmip6_data(files, "sfcWindmax", V.START_YEAR, V.END_YEAR)
    if da is None:
        sys.exit(f"{model} {member}: no sfcWindmax files overlap {V.START_YEAR}-{V.END_YEAR}")
    units = str(da.attrs.get("units", ""))
    if not units.replace(" ", "").lower() in ("ms-1", "m/s", "ms**-1", "m.s-1", "m s-1", "ms^-1"):
        raise RuntimeError(f"{model} {member}: unexpected sfcWindmax units '{units}'")
    yrs = da.time.dt.year.values
    for y in range(V.START_YEAR, V.END_YEAR + 1):
        n = int((yrs == y).sum())
        if n not in (360, 365, 366):
            raise RuntimeError(f"{model} {member}: sfcWindmax has {n} days in {y} (missing or partial year)")
    if np.unique(da.time.values).size != da.time.size:
        raise RuntimeError(f"{model} {member}: duplicate days in sfcWindmax")
    return da, lat, lon


def train(model, member, y0, y1, out_dir, limit_cells, overwrite):
    tag = f"_train{y0}-{y1}_nq{NQ}"
    out_pkl = os.path.join(out_dir, f"mapping_factors_multiplicative_{model}_{member}_sfcwindmax_max{tag}.pkl")
    out_info = out_pkl.replace(".pkl", "_cellinfo.pkl")
    if os.path.exists(out_pkl) and not overwrite:
        print(f"Skipping: {out_pkl} exists", flush=True)
        return
    st_ids, st_lat, st_lon = V.load_station_table()
    cache = V.StationCache(V.DEFAULT_CACHE, "max")
    conus_gdf = gpd.read_file(V.CONUS_SHP)

    da, lat, lon = load_sfcwindmax(model, member)
    vals = da.values
    times = da.time.values
    day_idx, years = V.model_day_index(da.time)
    if day_idx.min() < 0 or day_idx.max() >= V.N_DAYS:
        raise RuntimeError(f"{model} {member}: model days fall outside the station axis (calendar problem)")
    in_train = (years >= y0) & (years <= y1)

    dlat_km = H.great_circle_dist_km(lon[1], lat[1], lon[1], lat[2]); dlon_km = H.great_circle_dist_km(lon[1], lat[1], lon[2], lat[1])
    dlat_d, dlon_d = abs(lat[2] - lat[1]), abs(lon[2] - lon[1])
    n_lat, n_lon = vals.shape[1], vals.shape[2]
    mapping = [[0 for _ in range(n_lon)] for _ in range(n_lat)]
    info = {"stations": np.empty((n_lat, n_lon), dtype=object), "kind": np.full((n_lat, n_lon), "", dtype=object),
            "n_train_days": np.zeros((n_lat, n_lon), dtype=int), "failed": []}
    n_trained = 0
    for i in range(n_lat):
        for j in range(n_lon):
            if limit_cells and n_trained >= limit_cells:
                break
            if not conus_gdf.contains(Point(lon[j] - 360.0, lat[i])).any():
                continue
            stations, kind = V.select_stations(lat[i], lon[j], st_ids, st_lat, st_lon, dlat_d, dlon_d, dlat_km, dlon_km)
            if not stations:
                continue
            series = [cache.get(s) for s in stations]
            series = [s for s in series if np.isfinite(s).any()]
            if not series:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                obs_daily = np.nanmean(np.vstack(series), axis=0) if len(series) > 1 else series[0]
            obs = obs_daily[day_idx]
            mod = vals[:, i, j]
            keep = np.isfinite(obs) & np.isfinite(mod) & in_train
            if keep.sum() == 0:
                continue
            ref = xr.DataArray(obs[keep], coords={"time": times[keep]}, dims=["time"]); ref.attrs["units"] = "m/s"
            hist = xr.DataArray(mod[keep], coords={"time": times[keep]}, dims=["time"]); hist.attrs["units"] = "m/s"
            try:
                QM = xsdba.EmpiricalQuantileMapping.train(ref, hist, nquantiles=NQ, kind="*")
                mapping[i][j] = QM.ds
                info["stations"][i, j] = list(stations); info["kind"][i, j] = kind; info["n_train_days"][i, j] = int(keep.sum())
                n_trained += 1
            except Exception as e:  # report, never swallow
                info["failed"].append((i, j, repr(e)[:200]))
        if limit_cells and n_trained >= limit_cells:
            break
    os.makedirs(out_dir, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(mapping, f)
    with open(out_info, "wb") as f:
        pickle.dump(info, f)
    print(f"{model} {member} sfcWindmax train {y0}-{y1}: trained {n_trained} cells, {len(info['failed'])} failures -> {out_pkl}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("member"); ap.add_argument("y0", type=int); ap.add_argument("y1", type=int)
    ap.add_argument("--out", default=DEFAULT_OUT); ap.add_argument("--limit-cells", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.out).startswith(os.path.abspath(os.path.join(V.DEFAULT_OUT, ".."))) and \
            not os.path.abspath(a.out).startswith(os.path.abspath(TEST_ROOT)):
        sys.exit("Refusing to write outside the sfcwindmax_test directory.")
    train(a.model, a.member, a.y0, a.y1, a.out, a.limit_cells, a.overwrite)
