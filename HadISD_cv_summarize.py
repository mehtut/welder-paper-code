"""
HadISD_cv_summarize.py

Summarizes the per-cell output of HadISD_cv_evaluate.py into one table per model/mode.

For each metric (quantiles, mean annual maximum, exceedance days yr-1 at 5-50 mph, seasonal mean / 95th percentile) and each version
(raw, cv = out-of-sample, insample = full-period mapping) it reports, across cells and both folds:
    median bias (model - observed), median absolute bias, and the share of cells in which the cross-validated correction has a smaller
    absolute bias than the raw model.
Exceedance metrics are scored only for cells/folds with >= 10 observed exceedance days in the test years (supported); the number of
supported cells is printed, and thresholds with no supported cells are reported as "not evaluable".

Usage:  python HadISD_cv_summarize.py CSV [CSV ...]
"""
import sys
import numpy as np
import pandas as pd

MIN_OBS_EXC = 10


def summarize(df, label):
    key = ["fold", "i", "j"]
    wide = df.pivot_table(index=key + ["metric"], columns="version", values="bias")
    obs = df[df.version == "raw"].set_index(key + ["metric"])["obs"]
    wide = wide.join(obs.rename("obs")).reset_index()
    nobs = wide[wide.metric.str.startswith("nobsexc_")][key + ["metric", "obs"]].copy()
    nobs["metric"] = nobs["metric"].str.replace("nobsexc_", "exc_", regex=False)
    nobs = nobs.rename(columns={"obs": "n_obs_exc"})
    wide = wide[~wide.metric.str.startswith("nobsexc_") & (wide.metric != "n_valid_days")].merge(nobs, on=key + ["metric"], how="left")
    lines = [f"=== {label}", f"{'metric':18s} {'n cells':>7s} | {'median bias':^28s} | {'median |bias|':^28s} | {'cv better than raw':>18s}",
             f"{'':18s} {'':>7s} | {'raw':>8s} {'cv':>8s} {'insamp':>8s} | {'raw':>8s} {'cv':>8s} {'insamp':>8s} | {'(% of cells)':>18s}"]
    order = [m for m in ["q0.5", "q0.9", "q0.95", "q0.99", "annual_max_mean"]] + \
            [f"exc_{t}mph" for t in range(5, 55, 5)] + [f"{s}_{k}" for s in ["DJF", "MAM", "JJA", "SON"] for k in ["mean", "q0.95"]]
    for m in order:
        d = wide[wide.metric == m].dropna(subset=["raw", "cv", "insample"])
        if m.startswith("exc_"):
            d = d[d.n_obs_exc >= MIN_OBS_EXC]
        if len(d) == 0:
            if m.startswith("exc_"):
                lines.append(f"{m:18s} {0:7d} | not evaluable (no cell with >= {MIN_OBS_EXC} observed exceedance days)")
            continue
        better = 100 * np.mean(np.abs(d["cv"]) < np.abs(d["raw"]))
        lines.append(f"{m:18s} {len(d):7d} | {d.raw.median():8.2f} {d.cv.median():8.2f} {d.insample.median():8.2f} | "
                     f"{d.raw.abs().median():8.2f} {d.cv.abs().median():8.2f} {d.insample.abs().median():8.2f} | {better:18.0f}")
    lines.append("units: m/s for quantiles, annual maxima, seasonal statistics; days/yr for exc_*")
    return "\n".join(lines)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(summarize(pd.read_csv(path), path.split("cv_eval_")[-1].replace(".csv", "")))
        print()
