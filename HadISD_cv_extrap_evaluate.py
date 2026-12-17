"""
HadISD_cv_extrap_evaluate.py

Sensitivity test for the treatment of model winds ABOVE THE TOP QUANTILE NODE, scored
out-of-sample against the held-out station observations, exactly like HadISD_cv_evaluate.py (same blocks, same observations, same
climatological metrics, same support criterion). It reuses the existing blocked-CV mapping files (cv_mapping_factors, 20 nodes) and
changes ONLY how values above the highest node (the model's 97.5th percentile in the training block) are adjusted:

    raw         uncorrected model wind
    const       current product: constant extrapolation, values above the top node are scaled by the top node's factor
    additive    continuous alternative: top node value * factor + (wind - top node value), i.e. the excess above the top node is kept as is
    nocorr      bounding case: no correction above the top node (wind unchanged; discontinuous at the node)

Below the top node all three corrected versions are identical (nearest-node factor, near-zero-factor rule AF < 0.01 -> 1.0 as in the product).
Rows carry the cell latitude/longitude so results can be split by region (west/east of 105W, as in Section 4.4).

Usage:  python HadISD_cv_extrap_evaluate.py MODEL MEMBER [--out DIR] [--cvdir DIR]
Writes: <out>/cv_eval_extrap_{model}_{member}_max.csv   (only inside rerun_2026-11/extrap_test; never touches cv_results/)
"""
import os
import sys
import argparse
import pickle
import warnings
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import HadISD_windspeed_correction as H  # noqa: E402
import HadISD_windspeed_correction_v2 as V  # noqa: E402
import HadISD_cv_evaluate as E  # noqa: E402  (reuses clamp_af, adjust_series, cell_stats, FOLDS; importing does not run main)

TEST_ROOT = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/extrap_test"
NQ = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("member")
    ap.add_argument("--out", default=os.path.join(TEST_ROOT, "cv_results"))
    ap.add_argument("--cvdir", default=os.path.join(E.RERUN, "cv_mapping_factors"))
    a = ap.parse_args()
    if not os.path.abspath(a.out).startswith(os.path.abspath(TEST_ROOT)):
        sys.exit("Refusing to write outside the extrap_test directory.")
    os.makedirs(a.out, exist_ok=True)

    ec = a.model.startswith("EC-Earth")
    fd = H.get_cmip6_files(hist_base_dir=V.EC_HIST_BASE if ec else V.HIST_BASE, scenario_base_dir=V.EC_SCEN_BASE if ec else V.SCEN_BASE,
                           institution=V.INSTITUTION[a.model], model=a.model, experiment="ssp370")
    uas, lat, lon = H.load_cmip6_data(fd[a.member]["historical"]["uas"], "uas", V.START_YEAR, V.END_YEAR)
    vas, _, _ = H.load_cmip6_data(fd[a.member]["historical"]["vas"], "vas", V.START_YEAR, V.END_YEAR)
    if uas.time.size != vas.time.size:
        raise RuntimeError(f"{a.model} {a.member}: uas has {uas.time.size} days but vas has {vas.time.size}")
    ws_da = np.sqrt(np.square(uas) + np.square(vas))
    ws = ws_da.values
    times = ws_da.time.values
    day_idx, years = V.model_day_index(ws_da.time)
    months = ws_da.time.dt.month.values
    cache = V.StationCache(V.DEFAULT_CACHE, "max")

    rows = []
    for fold, (y0, y1) in E.FOLDS.items():
        base = f"mapping_factors_multiplicative_{a.model}_{a.member}_max_train{y0}-{y1}_nq{NQ}"
        cv_map = pickle.load(open(os.path.join(a.cvdir, base + ".pkl"), "rb"))
        info = pickle.load(open(os.path.join(a.cvdir, base + "_cellinfo.pkl"), "rb"))
        test = (years < y0) | (years > y1)
        n_cells = 0
        for i in range(len(cv_map)):
            for j in range(len(cv_map[0])):
                ds_cv = cv_map[i][j]
                if isinstance(ds_cv, int) and ds_cv == 0:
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
                dsc = E.clamp_af(ds_cv)
                top = float(dsc["hist_q"].values.reshape(-1)[-1])     # model's top node value (q = 0.975) in the training block
                af_top = float(dsc["af"].values.reshape(-1)[-1])      # (clamped) factor of the top node
                rv = raw[finite]
                x_const = E.adjust_series(ds_cv, rv, t_test[finite])
                above = rv > top
                # sanity: constant extrapolation must equal raw * top-node factor above the top node
                if above.any() and not np.allclose(x_const[above], rv[above] * af_top, rtol=1e-4, atol=1e-4):
                    raise RuntimeError(f"{a.model} cell ({i},{j}): constant extrapolation is not raw*af_top above the top node")
                x_add = x_const.copy(); x_add[above] = top * af_top + (rv[above] - top)
                x_no = x_const.copy(); x_no[above] = rv[above]
                versions = {}
                for name, vals in (("raw", rv), ("const", x_const), ("additive", x_add), ("nocorr", x_no)):
                    full = np.full(raw.shape, np.nan); full[finite] = vals
                    versions[name] = full
                for version, x in versions.items():
                    st = E.cell_stats(o, x, months[test], years[test])
                    if st is None:
                        continue
                    for metric, (vo, vm) in st.items():
                        rows.append((fold, i, j, float(lat[i]), float(lon[j]), version, metric, vo, vm))
                n_cells += 1
        print(f"fold {fold} (train {y0}-{y1}, test the other block): {n_cells} cells evaluated", flush=True)

    df = pd.DataFrame(rows, columns=["fold", "i", "j", "lat", "lon_e", "version", "metric", "obs", "model"])
    df["bias"] = df["model"] - df["obs"]
    out_csv = os.path.join(a.out, f"cv_eval_extrap_{a.model}_{a.member}_max.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
