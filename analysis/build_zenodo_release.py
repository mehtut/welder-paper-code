"""Build the Zenodo dataset record (staging dir). Copies of the multi-model-mean files with clear names + CF-style
metadata; masks; per-member warming-window CSV; env files. Source files are never modified."""
import xarray as xr, numpy as np, shutil, os, datetime
SRC = '/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11/'
STG = '/pscratch/sd/e/ebercosh/WELDER2/zenodo_dataset_staging/'
REV = '/global/u2/e/ebercosh/Python/WELDER_revision/'
MODELS = 'AWI-CM-1-1-MR, BCC-CSM2-MR, CNRM-CM6-1, CNRM-ESM2-1, EC-Earth3, EC-Earth3-Veg, INM-CM4-8, INM-CM5-0, IPSL-CM6A-LR'
PROD = {'dailymax': ('corrected_windspeeds_max', 'daily maximum (primary product)',
                     'Multiplicative empirical quantile mapping (xsdba 0.5.0; 20 nodes q=0.025-0.975; one annual mapping per grid cell) of CMIP6 daily wind speed onto HadISD v3.4.3 station DAILY MAXIMUM wind speed, trained 1980-2014.'),
        'dailyavg': ('corrected_windspeeds', 'daily average (reference product)',
                     'Multiplicative empirical quantile mapping (xsdba 0.5.0; 20 nodes q=0.025-0.975; one annual mapping per grid cell) of CMIP6 daily wind speed onto HadISD v3.4.3 station DAILY MEAN wind speed, trained 1980-2014.')}
for prod, (d, plabel, method) in PROD.items():
    for kind, kname in (('corrected', 'bias_corrected'), ('uncorrected', 'uncorrected')):
        for ssp in ('ssp245', 'ssp370', 'ssp585'):
            src = f'{SRC}{d}/WELDER2_multimodel_mean_windspeed_{kind}_{ssp}.nc'
            ds = xr.open_dataset(src).load()
            out = f'{STG}WELDER2_exceedance_days_{prod}_{kname}_{ssp}_multimodel_mean.nc'
            a = ds['windspeed_days']
            a.attrs.update(long_name='annual number of days with daily wind speed above the threshold', units='days yr-1',
                           comment='Strictly greater than threshold. Value = percentile (see coordinate "percentile") of the distribution of annual exceedance-day counts within a 20-year warming-level window (interannual variability; not a confidence interval or inter-model uncertainty), assigned to the window midpoint year and linearly interpolated between midpoints to an annual series. Multi-model mean = mean over models of per-model values (members averaged within each model first, then regridded, then models averaged equally); it is a mean of percentiles, not a percentile of a pooled distribution.')
            ds['threshold'].attrs.update(long_name='wind speed threshold', units='mph', comment='1 mph = 0.44704 m s-1; thresholds 5 to 195 mph at 10 mph steps (2.2 to 87.2 m s-1).')
            ds['percentile'].attrs.update(long_name='percentile of the annual exceedance-day counts within the 20-year window', units='percent')
            ds['time'].attrs.update(long_name='calendar year', units='year', comment='Window-midpoint series: 2004 = historical window 1994-2014; later values interpolated between warming-level window midpoints (+1.5, +2.0, +3.0, +4.0 C). No extrapolation; series ends at the last available midpoint. Number of contributing models decreases after a model\'s last year (see README and Table S4 of the paper).')
            ds['latitude'].attrs.update(units='degrees_north'); ds['longitude'].attrs.update(units='degrees_east', comment='0-360 convention')
            ds.attrs.update(
                title=f'WELDER bias-corrected CMIP6 wind exceedance days, {plabel}, {kname.replace("_", "-")}, {ssp.upper()}, multi-model mean (CONUS)',
                product=plabel, scenario=ssp, models=MODELS, grid='1 x 1 degree (bilinear regridding with xESMF)',
                wind_definition=('Model: magnitude of the CMIP6 daily-mean (uas, vas) vector at 10 m. ' + ('Bias-corrected: ' + method if kind == 'corrected' else 'No bias correction applied.')),
                domain_note=('Cells outside the contiguous United States retain uncorrected model values in the bias-corrected files (see per-model cell-type masks).' if kind == 'corrected' else ''),
                intended_use='Statistically adjusted hazard indicator for exposure screening. Not an estimate of peak gust loads, event probability, return level or risk. Exceedance counts above about 20.1 m s-1 (45 mph) were not validated out of sample and depend on extrapolation above the highest quantile node.',
                source_paper='Bercos-Hickey, Patricola-DiRosario, Larsen and Risser, Scientific Reports (in revision)',
                conventions='CF-1.8', history=f'Written {datetime.date.today().isoformat()} from the final rerun outputs; see README.md')
            enc = {v: dict(zlib=True, complevel=4) for v in ds.data_vars}
            ds.to_netcdf(out, encoding=enc); print('wrote', os.path.basename(out), flush=True)
os.makedirs(STG + 'cell_type_masks', exist_ok=True)
for m in sorted(os.listdir(SRC + 'cell_masks')):
    shutil.copy2(SRC + 'cell_masks/' + m, STG + 'cell_type_masks/' + m)
shutil.copy2(REV + 'SI_table_S3_warming_windows.csv', STG + 'warming_windows_per_member.csv')
shutil.copy2(REV + 'SI_table_S1_members.csv', STG + 'ensemble_members.csv')
print('done')
