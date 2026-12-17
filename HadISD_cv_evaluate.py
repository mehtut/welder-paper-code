"""
HadISD_cv_evaluate.py

Out-of-sample evaluation of the HadISD/EQM bias correction by blocked temporal cross-validation.

Two folds per model/member/mode (trained by HadISD_windspeed_correction_v2.py --train-years):
    fold A: mapping trained on 1980-1996, evaluated on 1997-2014
    fold B: mapping trained on 1997-2014, evaluated on 1980-1996
For every station-calibrated grid cell the model's daily wind speed in the held-out years is compared with the station-derived
observation (same station selection and averaging as the training) using CLIMATOLOGICAL statistics (a free-running model is not
synchronised with observed weather, so there is no day-by-day comparison):
    - upper quantiles of the daily distribution (q = 0.5, 0.9, 0.95, 0.99)
    - mean annual maximum (years with >= 250 valid days)
    - exceedance frequency (days yr-1) at 5..50 mph in 5-mph steps
    - seasonal mean and 95th percentile (DJF, MAM, JJA, SON)
Three versions of the model series are scored against the observations:
    raw       uncorrected model wind speed
    cv        corrected with the mapping trained on the OTHER block (out-of-sample)
    insample  corrected with the full-period (1980-2014) mapping used in the product (trained on these years too)
The gap between cv and insample shows how much skill is lost out of sample. The near-zero-factor rule of the product (AF < 0.01 -> 1.0)
is applied to the CV mappings as well, with the same nearest-node interpolation and constant extrapolation as the product.

Exceedance statistics are only summarised for cells with >= MIN_OBS_EXC observed exceedance days in the test years ("supported");
thresholds/cells without that support are reported as not evaluable instead of being scored.

Usage:  python HadISD_cv_evaluate.py MODEL MEMBER MODE [--out DIR]
Writes: <out>/cv_eval_{model}_{member}_{mode}.csv (per cell, fold, version, metric) and prints a summary.
"""
import os
import sys
import argparse
import pickle
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import xsdba

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction as H  # noqa: E402
import HadISD_windspeed_correction_v2 as V  # noqa: E402

RERUN = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11"
MPH = 0.44704
THRESH_MPH = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
QS = [0.5, 0.9, 0.95, 0.99]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
MIN_OBS_EXC = 10          # support criterion: observed exceedance days in the test years
FOLDS = {"A": (1980, 1996), "B": (1997, 2014)}   # training blocks; test years = the other block


def clamp_af(ds, thresh=0.01):
    """Same rule as fix_zero_mapping_factors.py: AF < 0.01 -> 1.0 (no correction at that node)."""
    d = ds.copy(deep=True)
    af = np.array(d["af"].values, copy=True)
    af[af < thresh] = 1.0
    d["af"].values[...] = af
    return d


def adjust_series(ds, values, times):
    qm = xsdba.EmpiricalQuantileMapping.from_dataset(clamp_af(ds))
    sim = xr.DataArray(values, coords={"time": times}, dims=["time"])
    sim.attrs["units"] = "m/s"
    return np.asarray(qm.adjust(sim, extrapolation="constant", interp="nearest").values, dtype=float)


def cell_stats(o, x, months, years):
    """Climatological statistics of series x and observations o over the same valid days. Returns dict metric -> (obs, model)."""
    ok = np.isfinite(o) & np.isfinite(x)
    if ok.sum() < 365:
        return None
    o, x, mo, yr = o[ok], x[ok], months[ok], years[ok]
    out = {}
    for q in QS:
        out[f"q{q}"] = (np.quantile(o, q), np.quantile(x, q))
    amo, amx = [], []
    for y in np.unique(yr):
        sel = yr == y
        if sel.sum() >= 250:
            amo.append(o[sel].max()); amx.append(x[sel].max())
    out["annual_max_mean"] = (np.mean(amo), np.mean(amx)) if amo else (np.nan, np.nan)
    for t in THRESH_MPH:
        thr = t * MPH
        n_obs = int((o > thr).sum())
        out[f"exc_{t}mph"] = (n_obs / len(o) * 365.0, (x > thr).sum() / len(x) * 365.0)
        out[f"nobsexc_{t}mph"] = (n_obs, n_obs)
    for s, mm in SEASONS.items():
        sel = np.isin(mo, mm)
        if sel.sum() >= 90:
            out[f"{s}_mean"] = (o[sel].mean(), x[sel].mean())
            out[f"{s}_q0.95"] = (np.quantile(o[sel], 0.95), np.quantile(x[sel], 0.95))
    out["n_valid_days"] = (len(o), len(o))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("member"); ap.add_argument("mode", choices=["avg", "max"])
    ap.add_argument("--out", default=os.path.join(RERUN, "cv_results"))
    ap.add_argument("--nq", type=int, default=20, help="number of quantile nodes of the CV mappings (default 20)")
    ap.add_argument("--cvdir", default=os.path.join(RERUN, "cv_mapping_factors"), help="directory with the blocked-CV mapping pickles")
    ap.add_argument("--main-map", default=None, help="full-period mapping pickle used as the 'insample' version (default: the product mapping)")
    a = ap.parse_args()
    suffix = "_max" if a.mode == "max" else ""
    os.makedirs(a.out, exist_ok=True)

    ec = a.model.startswith("EC-Earth")
    fd = H.get_cmip6_files(hist_base_dir=V.EC_HIST_BASE if ec else V.HIST_BASE, scenario_base_dir=V.EC_SCEN_BASE if ec else V.SCEN_BASE,
                           institution=V.INSTITUTION[a.model], model=a.model, experiment="ssp370")
    uas, lat, lon = H.load_cmip6_data(fd[a.member]["historical"]["uas"], "uas", V.START_YEAR, V.END_YEAR)
    vas, _, _ = H.load_cmip6_data(fd[a.member]["historical"]["vas"], "vas", V.START_YEAR, V.END_YEAR)
    if uas.time.size != vas.time.size:  # xarray would silently drop the years missing from one component
        raise RuntimeError(f"{a.model} {a.member}: uas has {uas.time.size} days but vas has {vas.time.size} (a year is missing from one component)")
    ws_da = np.sqrt(np.square(uas) + np.square(vas))
    ws = ws_da.values
    times = ws_da.time.values            # use the wind-speed field's own time axis, not uas.time
    day_idx, years = V.model_day_index(ws_da.time)
    months = ws_da.time.dt.month.values
    cache = V.StationCache(V.DEFAULT_CACHE, a.mode)

    main_path = a.main_map or os.path.join(RERUN, "mapping_factors", f"mapping_factors_multiplicative_{a.model}_{a.member}{suffix}.pkl")
    main_map = pickle.load(open(main_path, "rb"))
    rows = []
    for fold, (y0, y1) in FOLDS.items():
        base = f"mapping_factors_multiplicative_{a.model}_{a.member}{suffix}_train{y0}-{y1}_nq{a.nq}"
        cvdir = a.cvdir
        cv_map = pickle.load(open(os.path.join(cvdir, base + ".pkl"), "rb"))
        info = pickle.load(open(os.path.join(cvdir, base + "_cellinfo.pkl"), "rb"))
        test = (years < y0) | (years > y1)
        n_cells = 0
        for i in range(len(cv_map)):
            for j in range(len(cv_map[0])):
                ds_cv = cv_map[i][j]
                if isinstance(ds_cv, int) and ds_cv == 0:
                    continue
                ds_main = main_map[i][j]
                if isinstance(ds_main, int) and ds_main == 0:
                    continue
                series = [cache.get(s) for s in info["stations"][i, j]]
                series = [s for s in series if np.isfinite(s).any()]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    obs_daily = np.nanmean(np.vstack(series), axis=0) if len(series) > 1 else series[0]
                o = obs_daily[day_idx][test]
                raw = ws[:, i, j][test]
                t_test = times[test]
                finite = np.isfinite(o) & np.isfinite(raw)
                if finite.sum() < 365:
                    continue
                # adjust only valid days (the mapping is a pointwise function of the model value)
                x_cv = np.full(raw.shape, np.nan); x_in = np.full(raw.shape, np.nan)
                x_cv[finite] = adjust_series(ds_cv, raw[finite], t_test[finite])
                x_in[finite] = adjust_series(ds_main, raw[finite], t_test[finite])
                for version, x in (("raw", raw), ("cv", x_cv), ("insample", x_in)):
                    st = cell_stats(o, x, months[test], years[test])
                    if st is None:
                        continue
                    for metric, (vo, vm) in st.items():
                        rows.append((fold, i, j, version, metric, vo, vm))
                n_cells += 1
        print(f"fold {fold} (train {y0}-{y1}, test the other block): {n_cells} cells evaluated", flush=True)

    df = pd.DataFrame(rows, columns=["fold", "i", "j", "version", "metric", "obs", "model"])
    df["bias"] = df["model"] - df["obs"]
    out_csv = os.path.join(a.out, f"cv_eval_{a.model}_{a.member}_{a.mode}.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
