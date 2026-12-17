"""Compare 100-node vs 20-node out-of-sample CV (daily-max, first member). Usage: python cv_nq100_vs_nq20.py"""
import glob, os
import numpy as np, pandas as pd
R = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11"
key = ["fold", "i", "j", "metric"]
mets = ["q0.5", "q0.9", "q0.99", "annual_max_mean"] + [f"exc_{t}mph" for t in (25, 35, 45, 50)]
print(f"{'model':16s} {'metric':16s} {'n':>5s} | med bias raw  cv20  cv100 | med|bias| cv20 cv100 | %better_than_raw cv20 cv100 | %cv100<cv20")
for f100 in sorted(glob.glob(f"{R}/cv_results_nq100/cv_eval_*_max.csv")):
    name = os.path.basename(f100)
    f20 = f"{R}/cv_results/{name}"
    d20 = pd.read_csv(f20); d100 = pd.read_csv(f100)
    def wide(d):
        w = d.pivot_table(index=key, columns="version", values="bias")
        n = d[(d.version == "raw") & d.metric.str.startswith("nobsexc_")].copy()
        n["metric"] = n.metric.str.replace("nobsexc_", "exc_"); n = n.set_index(key)["obs"].rename("nobs")
        return w.join(n)
    w20, w100 = wide(d20), wide(d100)
    j = w20[["raw", "cv", "nobs"]].join(w100[["cv"]], lsuffix="20", rsuffix="100", how="inner").reset_index()
    for m in mets:
        d = j[j.metric == m].dropna(subset=["raw", "cv20", "cv100"])
        if m.startswith("exc_"): d = d[d.nobs >= 10]
        if len(d) == 0: continue
        print(f"{name[8:-8][:16]:16s} {m:16s} {len(d):5d} | {d.raw.median():8.2f} {d.cv20.median():6.2f} {d.cv100.median():6.2f} | "
              f"{d.cv20.abs().median():6.2f} {d.cv100.abs().median():6.2f} | {100*np.mean(d.cv20.abs()<d.raw.abs()):5.0f} {100*np.mean(d.cv100.abs()<d.raw.abs()):5.0f} | {100*np.mean(d.cv100.abs()<d.cv20.abs()):5.0f}")
