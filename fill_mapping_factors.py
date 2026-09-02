"""
fill_mapping_factors.py

Fills missing entries (zeros) in mapping_factors_multiplicative_{model}_{ensemble}.pkl
files using 2D linear interpolation via scipy.interpolate.griddata. Only cells inside
the convex hull of the existing data are filled; cells outside (ocean, etc.) remain zero.

For each missing-but-fillable cell:
  - af and hist_q are interpolated from surrounding cells at each quantile
  - Dataset attributes are copied from the nearest neighbour with real data

Automatically discovers all mapping_factors_multiplicative_*.pkl files in the current
directory (excluding already-filled files) and processes each one.
"""

import glob
import re
import pickle
import copy
import numpy as np
import xarray as xr
from scipy.interpolate import griddata
from scipy.spatial import cKDTree


ensemble_pattern = re.compile(r'(r\d+i\d+p\d+f\d+)')


def fill_mapping_factors(input_file, output_file):

    print(f"\nLoading {input_file} ...")
    with open(input_file, "rb") as f:
        data = pickle.load(f)

    nrows = len(data)
    ncols = len(data[0])
    print(f"Grid size: {nrows} rows x {ncols} cols ({nrows * ncols} cells total)")

    # ---------------------------------------------------------------------------
    # Build presence mask and locate data/missing cells
    # ---------------------------------------------------------------------------
    present_mask = np.zeros((nrows, ncols), dtype=bool)
    for i in range(nrows):
        for j in range(ncols):
            val = data[i][j]
            if not (isinstance(val, int) and val == 0):
                present_mask[i, j] = True

    present_ij = np.argwhere(present_mask)
    missing_ij = np.argwhere(~present_mask)
    print(f"Present cells : {len(present_ij)}")
    print(f"Missing cells : {len(missing_ij)}")

    if len(present_ij) == 0:
        print("No data found in this pkl file — skipping.")
        return

    # ---------------------------------------------------------------------------
    # Extract af and hist_q into 3D arrays (nrows x ncols x n_quantiles)
    # ---------------------------------------------------------------------------
    _example_ds = data[present_ij[0, 0]][present_ij[0, 1]]
    quantiles   = _example_ds.coords["quantiles"].values
    group       = _example_ds.coords["group"].values
    n_q         = len(quantiles)

    af_grid     = np.full((nrows, ncols, n_q), np.nan)
    hist_q_grid = np.full((nrows, ncols, n_q), np.nan)

    for i, j in present_ij:
        ds = data[i][j]
        af_grid[i, j, :]     = ds["af"].values[0, :]
        hist_q_grid[i, j, :] = ds["hist_q"].values[0, :]

    # ---------------------------------------------------------------------------
    # Interpolate each quantile level with griddata (linear, convex hull only)
    # ---------------------------------------------------------------------------
    print("Interpolating ...")
    src_pts = present_ij.astype(float)
    tgt_pts = missing_ij.astype(float)

    af_interp     = np.full((len(missing_ij), n_q), np.nan)
    hist_q_interp = np.full((len(missing_ij), n_q), np.nan)

    for q_idx in range(n_q):
        af_vals     = af_grid[present_ij[:, 0], present_ij[:, 1], q_idx]
        hist_q_vals = hist_q_grid[present_ij[:, 0], present_ij[:, 1], q_idx]
        af_interp[:, q_idx]     = griddata(src_pts, af_vals,     tgt_pts, method="linear")
        hist_q_interp[:, q_idx] = griddata(src_pts, hist_q_vals, tgt_pts, method="linear")

    fillable_mask = ~np.isnan(af_interp[:, 0])
    n_filled = fillable_mask.sum()
    print(f"Cells filled by interpolation : {n_filled}")
    print(f"Cells outside convex hull (left as 0) : {(~fillable_mask).sum()}")

    # ---------------------------------------------------------------------------
    # Find nearest neighbour with data for each fillable cell (for attributes)
    # ---------------------------------------------------------------------------
    tree      = cKDTree(src_pts)
    _, nn_idx = tree.query(tgt_pts[fillable_mask])

    # ---------------------------------------------------------------------------
    # Reconstruct xarray Datasets and write back into the list
    # ---------------------------------------------------------------------------
    print("Reconstructing Datasets ...")
    data_filled = copy.deepcopy(data)
    fillable_indices = np.where(fillable_mask)[0]

    for k, m_idx in enumerate(fillable_indices):
        i, j = missing_ij[m_idx]
        nn_i, nn_j = present_ij[nn_idx[k]]
        src_ds = data[nn_i][nn_j]

        new_af = xr.DataArray(
            data   = af_interp[m_idx, :].reshape(1, n_q),
            dims   = ["group", "quantiles"],
            coords = {"group": group, "quantiles": quantiles},
        ).astype("float64")

        new_hist_q = xr.DataArray(
            data   = hist_q_interp[m_idx, :].reshape(1, n_q).astype("float32"),
            dims   = ["group", "quantiles"],
            coords = {"group": group, "quantiles": quantiles},
        ).astype("float32")

        new_ds = xr.Dataset(
            {"af": new_af, "hist_q": new_hist_q},
            attrs = dict(src_ds.attrs),
        )
        data_filled[i][j] = new_ds

    # ---------------------------------------------------------------------------
    # Sanity check and save
    # ---------------------------------------------------------------------------
    filled_count = sum(
        1
        for i in range(nrows)
        for j in range(ncols)
        if not (isinstance(data_filled[i][j], int) and data_filled[i][j] == 0)
    )
    print(f"Sanity check — cells with data after filling: {filled_count} (was {len(present_ij)} before)")

    print(f"Saving to {output_file} ...")
    with open(output_file, "wb") as f:
        pickle.dump(data_filled, f)
    print("Done.")


def main():
    # find all raw (unfilled) mapping factor pkl files
    raw_files = [f for f in glob.glob('mapping_factors_multiplicative_*.pkl') if 'filled' not in f]

    if not raw_files:
        print("No mapping factor pkl files found.")
        return

    for raw_file in raw_files:
        # parse model, ensemble, and optional mode suffix from filename
        # supports: mapping_factors_multiplicative_{model}_{ensemble}.pkl
        #       and mapping_factors_multiplicative_{model}_{ensemble}_max.pkl
        middle = raw_file.replace('mapping_factors_multiplicative_', '').replace('.pkl', '')
        match = ensemble_pattern.search(middle)
        if not match:
            print(f"Could not parse ensemble from {raw_file}, skipping.")
            continue
        ensemble = match.group(1)
        model = middle[:middle.index(ensemble)-1]
        # anything after the ensemble ID (e.g. '_max') is a mode suffix
        ensemble_end = middle.index(ensemble) + len(ensemble)
        mode_suffix = middle[ensemble_end:]  # '' or '_max'
        output_file = f'mapping_factors_multiplicative_filled_{model}_{ensemble}{mode_suffix}.pkl'
        print(f"\nProcessing {model} {ensemble} ...")
        fill_mapping_factors(input_file=raw_file, output_file=output_file)


if __name__ == '__main__':
    main()
