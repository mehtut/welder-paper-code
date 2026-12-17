import glob, os
import numpy as np, pandas as pd
R = "/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11"
key = ["fold","i","j","metric"]
for label, d_ in (("nq20","cv_results"),("nq100","cv_results_nq100")):
    print("==", label)
    for f in sorted(glob.glob(f"{R}/{d_}/cv_eval_*_max.csv")):
        d = pd.read_csv(f)
        w = d.pivot_table(index=key, columns="version", values="bias")
        n = d[(d.version=="raw") & d.metric.str.startswith("nobsexc_")].copy()
        n["metric"] = n.metric.str.replace("nobsexc_","exc_"); n = n.set_index(key)["obs"].rename("nobs")
        w = w.join(n).reset_index()
        out = []
        for m in ("exc_30mph","exc_40mph"):
            x = w[w.metric==m].dropna(subset=["raw","cv"]); x = x[x.nobs>=10]
            out.append(f"{m[4:]}: n={len(x)} better={100*np.mean(x.cv.abs()<x.raw.abs()):.0f}%")
        a = w[w.metric=="exc_50mph"].dropna(subset=["raw"]); tot=len(a)
        out.append(f"50mph unsupported share={100*np.mean(a.nobs<10):.0f}% of {tot}")
        print(os.path.basename(f)[8:-8][:22].ljust(22), " | ".join(out))
