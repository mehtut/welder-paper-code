"""
WELDER_wind_multimodel_mean.py

Regrids corrected wind exceedance day NetCDFs from each model's native grid
to a common 1x1 degree grid using xesmf bilinear interpolation, then computes
a multi-model mean with equal model weighting (ensemble members averaged within
each model first).

Requires eConda2 environment (xesmf 0.8.8).
"""

import os
import sys
import glob
import re
import numpy as np
import xarray as xr
import xesmf as xe


ensemble_pattern = re.compile(r'(r\d+i\d+p\d+f\d+)')


def main():
    experiment = sys.argv[1] if len(sys.argv) > 1 else 'ssp370'
    mode = sys.argv[2] if len(sys.argv) > 2 else 'avg'
    variant = sys.argv[3] if len(sys.argv) > 3 else 'corrected'

    if experiment not in ('ssp245', 'ssp370', 'ssp585'):
        print(f"Unknown experiment: {experiment}. Must be ssp245, ssp370, or ssp585.")
        sys.exit(1)
    if mode not in ('avg', 'max'):
        print(f"Unknown mode: {mode}. Must be 'avg' or 'max'.")
        sys.exit(1)
    if variant not in ('corrected', 'uncorrected'):
        print(f"Unknown variant: {variant}. Must be 'corrected' or 'uncorrected'.")
        sys.exit(1)

    print(f"Experiment: {experiment}, Mode: {mode}, Variant: {variant}")

    in_dir = ('/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max' if mode == 'max'
              else '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds')
    # Optional: read from / write to a separate rerun directory (set WELDER_RERUN_DIR) instead of the original outputs.
    if os.environ.get('WELDER_RERUN_DIR'):
        in_dir = os.path.join(os.environ['WELDER_RERUN_DIR'], 'corrected_windspeeds_max' if mode == 'max' else 'corrected_windspeeds')
        print(f"WELDER_RERUN_DIR set: using {in_dir}")

    # 1x1 degree target grid covering CONUS extent
    target_lat = np.arange(21.0, 53.0, 1.0)   # 32 points
    target_lon = np.arange(233.0, 296.0, 1.0)  # 63 points
    ds_target = xr.Dataset({'lat': (['lat'], target_lat), 'lon': (['lon'], target_lon)})

    # Group files by model
    files = sorted(glob.glob(os.path.join(in_dir,
        f'WELDER2_global_*_windspeed_{variant}_{experiment}.nc')))
    if not files:
        print(f"No {variant} files found in {in_dir} for experiment {experiment}.")
        sys.exit(1)

    model_files = {}
    for f in files:
        bn = os.path.basename(f)
        match = ensemble_pattern.search(bn)
        if not match:
            continue
        ens = match.group(1)
        model = bn.replace('WELDER2_global_', '').replace(
            f'_{ens}_windspeed_{variant}_{experiment}.nc', '')
        model_files.setdefault(model, []).append(f)

    print(f"Found {len(model_files)} models, {len(files)} total ensemble files.")

    # CanESM5 excluded entirely — resolution too coarse (~2.8x2.8 deg) for meaningful regridding
    exclude_models = {'CanESM5'}
    # Experiment-specific cutoff years — models with shorter records contribute NaN beyond their
    # end year; models ending before cutoff are included up to their natural end.
    # ssp370: 7 models reach 2076 with full coverage; AWI (2064) and BCC (2074) contribute partial
    # ssp245: models reach warming levels later under lower forcing; cutoff 2063 keeps AWI (2039),
    #         BCC (2057), INM-CM4-8 (2063), and all longer models
    # ssp585: cutoff 2069 (fixed 2026-07-17, was a 2076 placeholder copied from ssp370 and never
    #         updated); under high forcing all models cross warming levels earlier/closer together,
    #         so 2076 left only 2/9 models present. 2069 keeps 7 models (matches ssp245/ssp370
    #         structure); BCC (2065) and IPSL-CM6A-LR (2066) contribute partial, as documented
    #         short-record exceptions.
    end_year_cutoffs = {'ssp245': 2063, 'ssp370': 2076, 'ssp585': 2069}
    end_year_cutoff = end_year_cutoffs[experiment]
    print(f"Using end year cutoff: {end_year_cutoff}")

    model_means = []

    for model, flist in sorted(model_files.items()):
        if model in exclude_models:
            print(f"\n{model}: excluded (coarse resolution)")
            continue

        print(f"\n{model}: {len(flist)} ensemble(s)")
        ensemble_arrays = []
        regridder = None

        for f in flist:
            ens = ensemble_pattern.search(os.path.basename(f)).group(1)
            print(f"  Regridding {ens}...")
            ds = xr.open_dataset(f)
            # xesmf requires lat/lon dimension names
            da = ds['windspeed_days'].rename({'latitude': 'lat', 'longitude': 'lon'})
            if regridder is None:
                regridder = xe.Regridder(da, ds_target, method='bilinear')
            ensemble_arrays.append(regridder(da))
            ds.close()

        # Equal ensemble weighting within model; clip to cutoff year
        model_mean = xr.concat(ensemble_arrays, dim='ensemble').mean(dim='ensemble')
        model_mean = model_mean.sel(time=model_mean.time <= end_year_cutoff)
        model_means.append(model_mean)

    print(f"\nComputing multi-model mean across {len(model_means)} models "
          f"(skipna=True; AWI and BCC contribute only up to their end years)...")
    mmmean = xr.concat(model_means, dim='model').mean(dim='model')

    # Restore coordinate names for consistency with other WELDER output files
    mmmean = mmmean.rename({'lat': 'latitude', 'lon': 'longitude'})
    out_ds = xr.Dataset({'windspeed_days': mmmean})
    out_file = os.path.join(in_dir,
        f'WELDER2_multimodel_mean_windspeed_{variant}_{experiment}.nc')
    out_ds.to_netcdf(out_file)
    print(f"Saved {out_file}")


if __name__ == '__main__':
    main()
