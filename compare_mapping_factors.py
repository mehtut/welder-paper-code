"""
compare_mapping_factors.py

Compares OLD mapping factors (trained with the masked-mean bug, then clamped by
fix_zero_mapping_factors.py) with NEW mapping factors from HadISD_windspeed_correction_v2.py.

Expected result if the v2 rewrite is faithful: cells that use a single station are unchanged
(apart from the old clamp of AF < 0.01 to 1.0); only multi-station cells change.

Usage:
    python compare_mapping_factors.py OLD_PKL NEW_PKL
    e.g. python compare_mapping_factors.py mapping_factors_multiplicative_EC-Earth3_r4i1p1f1.pkl \
         /pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/mapping_factors/mapping_factors_multiplicative_EC-Earth3_r4i1p1f1.pkl
NEW_PKL's *_cellinfo.pkl (written next to it) tells which cells were multi-station vs nearest-station.
"""
import sys
import pickle
import numpy as np


def af_array(ds):
    return np.asarray(ds["af"].values[0], dtype=float)


def main():
    old_path, new_path = sys.argv[1], sys.argv[2]
    old = pickle.load(open(old_path, "rb")); new = pickle.load(open(new_path, "rb"))
    info = pickle.load(open(new_path.replace(".pkl", "_cellinfo.pkl"), "rb"))
    present = lambda x: not (isinstance(x, int) and x == 0)
    n_lat, n_lon = len(new), len(new[0])
    assert (len(old), len(old[0])) == (n_lat, n_lon), "grid shapes differ"

    only_old, only_new, both = [], [], []
    for i in range(n_lat):
        for j in range(n_lon):
            po, pn = present(old[i][j]), present(new[i][j])
            if po and pn: both.append((i, j))
            elif po: only_old.append((i, j))
            elif pn: only_new.append((i, j))
    print(f"cells with a mapping: old {len(both)+len(only_old)}, new {len(both)+len(only_new)} | in both {len(both)}, only old {len(only_old)}, only new {len(only_new)}")
    print(f"training failures in new run: {len(info['failed'])}")

    for label, kind in (("single-station ('nearest')", "nearest"), ("multi-station ('multi')", "multi")):
        cells = [(i, j) for i, j in both if info["kind"][i, j] == kind]
        if not cells:
            print(f"\n{label}: no cells"); continue
        rel = np.array([np.abs(af_array(new[i][j]) / af_array(old[i][j]) - 1.0) for i, j in cells])  # (cells, 20 nodes)
        diff_cell = rel.max(axis=1)
        print(f"\n{label}: {len(cells)} cells")
        print(f"  max relative AF change per cell: median {np.median(diff_cell):.4f}, p90 {np.quantile(diff_cell, .9):.3f}, max {diff_cell.max():.3f}")
        print(f"  cells changed by >1% at any node: {(diff_cell > .01).sum()}  | >10%: {(diff_cell > .10).sum()}  | >50%: {(diff_cell > .50).sum()}")
        for node, name in ((0, "lowest node (q=0.025)"), (9, "median node (q=0.475)"), (19, "top node (q=0.975)")):
            ratio = np.array([af_array(new[i][j])[node] / af_array(old[i][j])[node] for i, j in cells])
            print(f"  new/old AF at {name}: median {np.median(ratio):.3f}, p10 {np.quantile(ratio, .1):.3f}, p90 {np.quantile(ratio, .9):.3f}")

    n_new_small = sum(1 for i in range(n_lat) for j in range(n_lon) if present(new[i][j]) and af_array(new[i][j]).min() < 0.01)
    n_old_clamped_ones = sum(1 for i, j in both if (af_array(old[i][j]) == 1.0).any())
    print(f"\nnew cells with any AF < 0.01 (before any clamp): {n_new_small}")
    print(f"old cells with any AF exactly 1.0 (likely clamped by fix_zero): {n_old_clamped_ones}")


if __name__ == "__main__":
    main()
