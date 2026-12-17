"""
HadISD_sfcwindmax_cv_evaluate.py

Out-of-sample evaluation of the sfcWindmax-predictor EQM (see HadISD_sfcwindmax_cv_train.py), scored exactly like
HadISD_cv_evaluate.py (same folds, same observed daily-maximum series, same climatological metrics, same support criterion),
so the output can be compared cell by cell with the existing uas/vas-based CV results (cv_results/cv_eval_*_max.csv).

Versions written:  raw (uncorrected sfcWindmax) and cv (mapping trained on the other block). There is no 'insample' version
because no full-period sfcWindmax mapping is trained for this test.

Usage:  python HadISD_sfcwindmax_cv_evaluate.py MODEL MEMBER [--out DIR] [--cvdir DIR]
Writes: <out>/cv_eval_{model}_{member}_max_sfcwindmax.csv   (never touches cv_results/)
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
import HadISD_windspeed_correction_v2 as V  # noqa: E402
import HadISD_cv_evaluate as E  # noqa: E402  (reuses adjust_series, cell_stats, FOLDS; importing does not run main)
import HadISD_sfcwindmax_cv_train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("member")
    ap.add_argument("--out", default=os.path.join(T.TEST_ROOT, "cv_results"))
    ap.add_argument("--cvdir", default=T.DEFAULT_OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    da, lat, lon = T.load_sfcwindmax(a.model, a.member)
    ws = da.values
    times = da.time.values
    day_idx, years = V.model_day_index(da.time)
    months = da.time.dt.month.values
    cache = V.StationCache(V.DEFAULT_CACHE, "max")

    rows = []
    for fold, (y0, y1) in E.FOLDS.items():
        base = f"mapping_factors_multiplicative_{a.model}_{a.member}_sfcwindmax_max_train{y0}-{y1}_nq{T.NQ}"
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
                finite = np.isfinite(o) & np.isfinite(raw)
                if finite.sum() < 365:
                    continue
                x_cv = np.full(raw.shape, np.nan)
                x_cv[finite] = E.adjust_series(ds_cv, raw[finite], times[test][finite])
                for version, x in (("raw", raw), ("cv", x_cv)):
                    st = E.cell_stats(o, x, months[test], years[test])
                    if st is None:
                        continue
                    for metric, (vo, vm) in st.items():
                        rows.append((fold, i, j, version, metric, vo, vm))
                n_cells += 1
        print(f"fold {fold} (train {y0}-{y1}, test the other block): {n_cells} cells evaluated", flush=True)

    df = pd.DataFrame(rows, columns=["fold", "i", "j", "version", "metric", "obs", "model"])
    df["bias"] = df["model"] - df["obs"]
    out_csv = os.path.join(a.out, f"cv_eval_{a.model}_{a.member}_max_sfcwindmax.csv")
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
