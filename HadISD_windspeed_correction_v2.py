"""
HadISD_windspeed_correction_v2.py

Trains the multiplicative empirical quantile mapping (EQM) between HadISD station wind speed and
CMIP6 model wind speed at every CONUS grid cell with a matched station, exactly as
HadISD_windspeed_correction.py does, with these differences:

  1. Station daily series are read from the cache built by HadISD_build_station_cache.py instead
     of re-opening and re-resampling HadISD files for every cell/member/model.
  2. Station averaging uses np.nanmean over stations. Days on which EVERY station is missing are
     NaN and are dropped from training. (The original used the .data of a masked mean, which
     returned 0.0 m/s on those days and silently added calm-wind observations. Fixed 2026-11-18.)
  3. Per-cell metadata (stations used, number of training days) is written next to each pickle,
     so cells can later be flagged as station-calibrated / interpolated / uncorrected.
  4. Optional --train-years for blocked temporal cross-validation and --nquantiles for node
     sensitivity tests. Outputs go to a new directory and never overwrite the original pickles.

Station-to-grid selection is identical to the original: for each grid cell, stations inside a
one-cell lat/lon box; if more than one lies within half a cell spacing of the cell centre their
daily series are averaged, otherwise the single nearest station in the box is used.

The output pickle is a list-of-lists (lat_index, lon_index) of xarray Datasets (QM.ds), or 0 where
no mapping was trained, i.e. the same format fill_mapping_factors.py and
HadISD_apply_windspeed_correction.py already read.

Usage:
    python HadISD_windspeed_correction_v2.py MODEL MODE [--members r1i1p1f1,r2i1p1f1]
        [--out DIR] [--cache DIR] [--train-years 1980 2014] [--nquantiles 20] [--overwrite]
        [--limit-cells N]
    MODE is 'avg' (daily mean) or 'max' (daily maximum).
"""
import os
import sys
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
import HadISD_windspeed_correction as H  # noqa: E402  (helpers only; importing does not run main)

REPO = os.path.dirname(os.path.abspath(__file__))
STATION_CSV = os.path.join(REPO, "hadisd_station_info_v343_2025f.csv")
CONUS_SHP = "/global/homes/e/ebercosh/Python/cb_2018_us_nation_20m.shp"
DEFAULT_CACHE = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/station_cache"
DEFAULT_OUT = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/mapping_factors"

HIST_BASE = "/global/cfs/projectdirs/m3522/cmip6/CMIP6/CMIP"
SCEN_BASE = "/global/cfs/projectdirs/m3522/cmip6/CMIP6/ScenarioMIP"
# EC-Earth3 / EC-Earth3-Veg: read the fresh ESGF download (Perlmutter mirror is stale), as in the original pipeline
EC_HIST_BASE = "/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/CMIP"
EC_SCEN_BASE = "/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/ScenarioMIP"

INSTITUTION = {
    "AWI-CM-1-1-MR": "AWI", "BCC-CSM2-MR": "BCC", "CNRM-CM6-1": "CNRM-CERFACS", "CNRM-ESM2-1": "CNRM-CERFACS",
    "EC-Earth3": "EC-Earth-Consortium", "EC-Earth3-Veg": "EC-Earth-Consortium", "INM-CM4-8": "INM",
    "INM-CM5-0": "INM", "IPSL-CM6A-LR": "IPSL",
}
START_YEAR, END_YEAR = 1980, 2014
N_DAYS = (np.datetime64(f"{END_YEAR}-12-31") - np.datetime64(f"{START_YEAR}-01-01")).astype(int) + 1
AXIS0 = np.datetime64(f"{START_YEAR}-01-01")


class StationCache:
    """Lazy reader of the per-station daily arrays; raises if a needed station is not cached."""

    def __init__(self, cache_dir, mode):
        self.cache_dir, self.key, self._mem = cache_dir, ("max" if mode == "max" else "avg"), {}

    def get(self, station):
        if station not in self._mem:
            path = os.path.join(self.cache_dir, f"{station}.npz")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Station {station} is not in the cache ({path}). Rebuild the cache; do not skip silently.")
            self._mem[station] = np.load(path)[self.key].astype(np.float64)
        return self._mem[station]


def load_station_table():
    t = H.open_csv_file(STATION_CSV)
    keep = [i for i, s in enumerate(t["STATION"]) if s[0] == "7"]
    return (np.array([t["STATION"][i] for i in keep]),
            np.array([float(t["LATITUDE"][i]) for i in keep]),
            np.array([float(t["LONGITUDE"][i]) for i in keep]))


def select_stations(cell_lat, cell_lon_east, st_ids, st_lat, st_lon, dlat_d, dlon_d, dlat_km, dlon_km):
    """Return (list of station ids to use, 'multi' | 'nearest' | None). Same rules as the original script.
    cell_lon_east is in 0-360; station longitudes are -180..180."""
    cell_lon = cell_lon_east - 360.0
    in_box = (np.abs(st_lat - cell_lat) <= dlat_d) & (np.abs(st_lon - cell_lon) <= dlon_d)
    if not in_box.any():
        return [], None
    idx = np.where(in_box)[0]
    dist = H.great_circle_dist_km(st_lon[idx], st_lat[idx], cell_lon, cell_lat)
    close = idx[dist < ((dlat_km + dlon_km) / 2.0) / 2.0]
    if len(close) > 1:
        return list(st_ids[close]), "multi"
    return [st_ids[idx[int(np.argmin(dist))]]], "nearest"


def model_day_index(time_coord):
    """Index of each model day on the Gregorian 1980-2014 station axis (handles no-leap calendars)."""
    y = time_coord.dt.year.values; m = time_coord.dt.month.values; d = time_coord.dt.day.values
    dates = np.array([f"{a:04d}-{b:02d}-{c:02d}" for a, b, c in zip(y, m, d)], dtype="datetime64[D]")
    return (dates - AXIS0).astype(int), y


def train_member(model, ensemble, file_dic, mode, args, conus_gdf, st_table, cache):
    suffix = ("_max" if mode == "max" else "")
    y0, y1 = args.train_years
    tag = "" if (y0, y1, args.nquantiles) == (START_YEAR, END_YEAR, 20) else f"_train{y0}-{y1}_nq{args.nquantiles}"
    out_pkl = os.path.join(args.out, f"mapping_factors_multiplicative_{model}_{ensemble}{suffix}{tag}.pkl")
    out_info = out_pkl.replace(".pkl", "_cellinfo.pkl")
    if os.path.exists(out_pkl) and not args.overwrite:
        print(f"Skipping {model} {ensemble}: {out_pkl} exists", flush=True)
        return
    st_ids, st_lat, st_lon = st_table

    uas, lat, lon = H.load_cmip6_data(file_dic[ensemble]["historical"]["uas"], "uas", START_YEAR, END_YEAR)
    vas, _, _ = H.load_cmip6_data(file_dic[ensemble]["historical"]["vas"], "vas", START_YEAR, END_YEAR)
    if uas is None or vas is None:
        print(f"No data for {model} {ensemble}", flush=True)
        return
    if uas.time.size != vas.time.size:  # xarray would silently drop the years missing from one component
        raise RuntimeError(f"{model} {ensemble}: uas has {uas.time.size} days but vas has {vas.time.size} (a year is missing from one component)")
    ws = np.sqrt(np.square(uas) + np.square(vas))
    ws_vals = ws.values  # (time, lat, lon)
    times = ws.time.values
    day_idx, years = model_day_index(ws.time)
    if day_idx.min() < 0 or day_idx.max() >= N_DAYS:
        raise RuntimeError(f"{model} {ensemble}: model days fall outside the station axis (calendar problem)")
    in_train = (years >= y0) & (years <= y1)

    dlat_km = H.great_circle_dist_km(lon[1], lat[1], lon[1], lat[2]); dlon_km = H.great_circle_dist_km(lon[1], lat[1], lon[2], lat[1])
    dlat_d, dlon_d = abs(lat[2] - lat[1]), abs(lon[2] - lon[1])

    n_lat, n_lon = ws_vals.shape[1], ws_vals.shape[2]
    mapping = [[0 for _ in range(n_lon)] for _ in range(n_lat)]
    info = {"stations": np.empty((n_lat, n_lon), dtype=object), "kind": np.full((n_lat, n_lon), "", dtype=object),
            "n_train_days": np.zeros((n_lat, n_lon), dtype=int), "failed": []}
    n_trained = 0
    for i in range(n_lat):
        for j in range(n_lon):
            if args.limit_cells and n_trained >= args.limit_cells:
                break
            if not conus_gdf.contains(Point(lon[j] - 360.0, lat[i])).any():
                continue
            stations, kind = select_stations(lat[i], lon[j], st_ids, st_lat, st_lon, dlat_d, dlon_d, dlat_km, dlon_km)
            if not stations:
                continue
            series = [cache.get(s) for s in stations]
            series = [s for s in series if np.isfinite(s).any()]  # stations with no data in 1980-2014 are skipped
            if not series:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                obs_daily = np.nanmean(np.vstack(series), axis=0) if len(series) > 1 else series[0]  # NaN where ALL stations missing
            obs = obs_daily[day_idx]
            mod = ws_vals[:, i, j]
            keep = np.isfinite(obs) & np.isfinite(mod) & in_train
            if keep.sum() == 0:
                continue
            ref = xr.DataArray(obs[keep], coords={"time": times[keep]}, dims=["time"]); ref.attrs["units"] = "m/s"
            hist = xr.DataArray(mod[keep], coords={"time": times[keep]}, dims=["time"]); hist.attrs["units"] = "m/s"
            try:
                QM = xsdba.EmpiricalQuantileMapping.train(ref, hist, nquantiles=args.nquantiles, kind="*")
                mapping[i][j] = QM.ds
                info["stations"][i, j] = list(stations); info["kind"][i, j] = kind; info["n_train_days"][i, j] = int(keep.sum())
                n_trained += 1
            except Exception as e:  # report, never swallow
                info["failed"].append((i, j, repr(e)[:200]))
        if args.limit_cells and n_trained >= args.limit_cells:
            break

    os.makedirs(args.out, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(mapping, f)
    with open(out_info, "wb") as f:
        pickle.dump(info, f)
    print(f"{model} {ensemble} {mode}: trained {n_trained} cells, {len(info['failed'])} failures -> {out_pkl}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("mode", choices=["avg", "max"])
    ap.add_argument("--members", default=None, help="comma-separated ensemble members (default: all with historical+ssp370)")
    ap.add_argument("--out", default=DEFAULT_OUT); ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--train-years", nargs=2, type=int, default=[START_YEAR, END_YEAR], metavar=("Y0", "Y1"))
    ap.add_argument("--nquantiles", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--limit-cells", type=int, default=0)
    args = ap.parse_args()
    if args.model not in INSTITUTION:
        sys.exit(f"Unknown model {args.model}; expected one of {sorted(INSTITUTION)}")

    ec = args.model.startswith("EC-Earth")
    file_dic = H.get_cmip6_files(hist_base_dir=EC_HIST_BASE if ec else HIST_BASE, scenario_base_dir=EC_SCEN_BASE if ec else SCEN_BASE,
                                 institution=INSTITUTION[args.model], model=args.model, experiment="ssp370")
    if not file_dic:
        sys.exit(f"No ensemble members found for {args.model}")
    members = args.members.split(",") if args.members else sorted(file_dic)
    missing = [m for m in members if m not in file_dic]
    if missing:
        sys.exit(f"Requested members not found for {args.model}: {missing}. Available: {sorted(file_dic)}")

    conus_gdf = gpd.read_file(CONUS_SHP)
    st_table = load_station_table()
    cache = StationCache(args.cache, args.mode)
    for ens in members:
        train_member(args.model, ens, file_dic, args.mode, args, conus_gdf, st_table, cache)


if __name__ == "__main__":
    main()
