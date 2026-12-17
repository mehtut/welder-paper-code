"""
HadISD_gapfill_withheld.py

Validation of the spatial gap-filling with WITHHELD station-calibrated cells.

The product fills grid cells without a station by 2-D linear interpolation (scipy griddata, grid-index coordinates, convex hull only) of the
adjustment factors (af) and model quantiles (hist_q), separately for each quantile node (fill_mapping_factors.py). Here the same interpolation is applied
to cells that DO have a station, after removing them (and their observations) from the interpolation:
    random   : station-calibrated cells split at random into 5 folds (neighbours of a withheld cell usually remain);
    blocked  : the grid is cut into 4x4-cell blocks and whole blocks are withheld (5 folds), which removes the neighbours as well (a harder test).
For each withheld cell inside the hull of the remaining cells, the model's daily-maximum wind speed (1980-2014, daily-max product, first member) is adjusted with
    raw        no correction
    interp     the interpolated mapping (built WITHOUT this cell's station)
    station    the cell's own station-trained mapping (the reference the interpolated mapping tries to reproduce)
and scored against the cell's station-derived daily maxima with the same climatological metrics as HadISD_cv_evaluate.py (99th percentile, mean annual
maximum, exceedance days at 5-50 mph, seasonal statistics). All use the product settings (20 nodes, nearest-node factor, constant extrapolation, AF < 0.01 -> 1).
Cells outside the hull of the remaining cells cannot be filled and are counted (rows with version 'outside_hull').

Reads only existing files; writes ONLY to rerun_2026-11/gapfill_test/.
Usage: python HadISD_gapfill_withheld.py MODEL MEMBER [--out DIR]
"""
import os
import sys
import argparse
import pickle
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import griddata

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction as H  # noqa: E402
import HadISD_windspeed_correction_v2 as V  # noqa: E402
import HadISD_cv_evaluate as E  # noqa: E402

TEST_ROOT = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/gapfill_test"
NFOLD = 5
BLOCK = 4


def folds_random(n, rng):
    return rng.permutation(n) % NFOLD


def folds_blocked(ij, rng):
    bid = (ij[:, 0] // BLOCK) * 1000 + (ij[:, 1] // BLOCK)
    ub = np.unique(bid)
    fb = dict(zip(ub, rng.permutation(len(ub)) % NFOLD))
    return np.array([fb[b] for b in bid])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("member")
    ap.add_argument("--out", default=os.path.join(TEST_ROOT, "results"))
    a = ap.parse_args()
    if not os.path.abspath(a.out).startswith(os.path.abspath(TEST_ROOT)):
        sys.exit("Refusing to write outside the gapfill_test directory.")
    os.makedirs(a.out, exist_ok=True)

    mp = pickle.load(open(f"{E.RERUN}/mapping_factors/mapping_factors_multiplicative_{a.model}_{a.member}_max.pkl", "rb"))
    info = pickle.load(open(f"{E.RERUN}/cellinfo/mapping_factors_multiplicative_{a.model}_{a.member}_max_cellinfo.pkl", "rb"))
    present = np.array([(i, j) for i in range(len(mp)) for j in range(len(mp[0])) if not (isinstance(mp[i][j], int) and mp[i][j] == 0)])
    template = mp[present[0][0]][present[0][1]]
    nq = template["af"].values.size
    AF = np.array([np.asarray(mp[i][j]["af"].values).reshape(-1) for i, j in present])
    HQ = np.array([np.asarray(mp[i][j]["hist_q"].values).reshape(-1) for i, j in present])
    print(f"{a.model} {a.member}: {len(present)} station-calibrated cells, {nq} nodes", flush=True)

    ec = a.model.startswith("EC-Earth")
    fd = H.get_cmip6_files(hist_base_dir=V.EC_HIST_BASE if ec else V.HIST_BASE, scenario_base_dir=V.EC_SCEN_BASE if ec else V.SCEN_BASE,
                           institution=V.INSTITUTION[a.model], model=a.model, experiment="ssp370")
    uas, lat, lon = H.load_cmip6_data(fd[a.member]["historical"]["uas"], "uas", V.START_YEAR, V.END_YEAR)
    vas, _, _ = H.load_cmip6_data(fd[a.member]["historical"]["vas"], "vas", V.START_YEAR, V.END_YEAR)
    if uas.time.size != vas.time.size:
        raise RuntimeError("uas/vas day counts differ")
    ws_da = np.sqrt(np.square(uas) + np.square(vas))
    ws = ws_da.values; times = ws_da.time.values
    day_idx, years = V.model_day_index(ws_da.time)
    months = ws_da.time.dt.month.values
    cache = V.StationCache(V.DEFAULT_CACHE, "max")

    def make_ds(af, hq):
        return xr.Dataset({"af": (("group", "quantiles"), af.reshape(1, -1).astype("float64")),
                           "hist_q": (("group", "quantiles"), hq.reshape(1, -1).astype("float32"))},
                          coords={"group": template.coords["group"], "quantiles": template.coords["quantiles"]}, attrs=dict(template.attrs))

    rows = []
    rng = np.random.default_rng(0)
    for scheme, fold_of in (("random", folds_random(len(present), rng)), ("blocked", folds_blocked(present, rng))):
        for k in range(NFOLD):
            w = np.where(fold_of == k)[0]; s = np.where(fold_of != k)[0]
            af_i = griddata(present[s].astype(float), AF[s], present[w].astype(float), method="linear")
            hq_i = griddata(present[s].astype(float), HQ[s], present[w].astype(float), method="linear")
            n_in = 0
            for m, idx in enumerate(w):
                i, j = present[idx]
                if np.isnan(af_i[m, 0]) or np.isnan(hq_i[m, 0]):
                    rows.append((scheme, k, i, j, float(lat[i]), float(lon[j]), "outside_hull", "n", 1.0, 1.0)); continue
                series = [cache.get(x) for x in info["stations"][i, j]]
                series = [x for x in series if np.isfinite(x).any()]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    obs_daily = np.nanmean(np.vstack(series), axis=0) if len(series) > 1 else series[0]
                o = obs_daily[day_idx]; raw = ws[:, i, j]
                fin = np.isfinite(o) & np.isfinite(raw)
                if fin.sum() < 365:
                    continue
                xi = np.full(raw.shape, np.nan); xs = np.full(raw.shape, np.nan)
                xi[fin] = E.adjust_series(make_ds(af_i[m], hq_i[m]), raw[fin], times[fin])
                xs[fin] = E.adjust_series(mp[i][j], raw[fin], times[fin])
                for version, x in (("raw", raw), ("interp", xi), ("station", xs)):
                    st = E.cell_stats(o, x, months, years)
                    if st is None:
                        continue
                    for metric, (vo, vm) in st.items():
                        rows.append((scheme, k, i, j, float(lat[i]), float(lon[j]), version, metric, vo, vm))
                n_in += 1
            print(f"{scheme} fold {k}: {len(w)} withheld, {n_in} evaluated inside hull", flush=True)

    df = pd.DataFrame(rows, columns=["scheme", "fold", "i", "j", "lat", "lon_e", "version", "metric", "obs", "model"])
    df["bias"] = df["model"] - df["obs"]
    out_csv = os.path.join(a.out, f"gapfill_eval_{a.model}_{a.member}_max.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
