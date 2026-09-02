"""
fix_zero_mapping_factors.py

Replaces near-zero adjustment factors (AF < 0.01) with 1.0 (no correction)
in all mapping factor pkl files (both unfilled and filled).

Near-zero AFs arise from multiplicative EQM when observed wind speeds at low
quantiles are zero or near-zero (calm days), producing physically invalid
corrections that would zero out model wind speeds.
"""

import glob
import pickle
import numpy as np


AF_MIN_THRESHOLD = 0.01


def fix_pkl(pkl_file):
    with open(pkl_file, 'rb') as f:
        mf = pickle.load(f)

    n_fixed = 0
    for i in range(len(mf)):
        for j in range(len(mf[0])):
            if mf[i][j] != 0 and mf[i][j] is not None:
                af = mf[i][j]['af'].values
                mask = af < AF_MIN_THRESHOLD
                if np.any(mask):
                    mf[i][j]['af'].values[mask] = 1.0
                    n_fixed += int(np.sum(mask))

    with open(pkl_file, 'wb') as f:
        pickle.dump(mf, f)

    return n_fixed


def main():
    all_pkls = glob.glob('mapping_factors_multiplicative_*.pkl')
    if not all_pkls:
        print('No pkl files found.')
        return

    print(f'Found {len(all_pkls)} pkl files.')
    total_fixed = 0
    for pkl_file in sorted(all_pkls):
        n_fixed = fix_pkl(pkl_file)
        if n_fixed > 0:
            print(f'  {pkl_file}: fixed {n_fixed} AF values')
        else:
            print(f'  {pkl_file}: OK')
        total_fixed += n_fixed

    print(f'\nDone. Total AF values fixed: {total_fixed}')


if __name__ == '__main__':
    main()
