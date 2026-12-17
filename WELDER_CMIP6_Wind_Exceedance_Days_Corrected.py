"""
WELDER_CMIP6_Wind_Exceedance_Days_Corrected.py

Calculates wind speed exceedance days from HadISD bias-corrected CMIP6 wind
speeds produced by HadISD_apply_windspeed_correction.py.

For each model/ensemble and warming level, loads the corrected NetCDF
(flat time x latitude x longitude), reshapes to (year, month, day=31, lat, lon),
and computes exceedance statistics identically to
WELDER_CMIP6_Wind_Exceedance_Days.py.

Bias-stationarity assumption: historical HadISD mapping factors are applied to
all warming level periods, assuming the model's wind speed bias does not change
with climate.
"""

import os
import sys
import glob
import numpy as np
import xarray as xr
import yaml
import datetime
from scipy.interpolate import interp1d


def reshape_to_year_month_day(windspeed_da, start_year, end_year):
	"""Reshape a flat (time, latitude, longitude) DataArray to a
	(year, month, day=31, lat, lon) numpy array. Shorter months are
	NaN-padded to 31 days to match the shape expected by
	calc_windspeed_exceedance_days."""
	ws = windspeed_da.isel(time=(windspeed_da.time.dt.year >= start_year) & (windspeed_da.time.dt.year <= end_year))
	years = np.unique(ws.time.dt.year.values)
	nlat = ws.shape[1]
	nlon = ws.shape[2]
	arr = np.full([len(years), 12, 31, nlat, nlon], np.nan)
	for year_index, year in enumerate(years):
		ws_year = ws.sel(time=str(year))
		for month_index in range(1, 13):
			ws_month = ws_year.sel(time=ws_year.time.dt.month == month_index)
			arr[year_index, month_index-1, 0:ws_month.shape[0], :, :] = ws_month.values
	return arr


def calc_windspeed_exceedance_days(thresholds, percentile_list, lat, lon, windspeed_array):
	# order is lat, lon, threshold, percentile
	windspeed_data_array = np.full([windspeed_array.shape[3], windspeed_array.shape[4], thresholds.shape[0], len(percentile_list)], np.nan)

	for lon_index in range(0, lon.shape[0]):
		lon_value = lon[lon_index]
		for lat_index in range(0, lat.shape[0]):
			lat_value = lat[lat_index]
			for threshold_index in range(0, thresholds.shape[0]):
				threshold = thresholds[threshold_index]
				windspeed_days_per_year = np.zeros((windspeed_array.shape[0], 12))
				for month_index in range(0, 12):
					windspeed_month = windspeed_array[:, month_index, :, lat_index, lon_index]
					if month_index in [1, 3, 5, 8, 10]: # February, April, June, September, November
						windspeed_month = windspeed_month[:, 0:np.argwhere(np.isnan(windspeed_month))[0, :][1]]
					windspeed_days_per_year[:, month_index] = np.sum((windspeed_month > threshold), axis=1)
					del windspeed_month
				for percentile_index in range(0, len(percentile_list)):
					windspeed_data_array[lat_index, lon_index, threshold_index, percentile_index] = np.percentile(np.sum(windspeed_days_per_year, axis=1), percentile_list[percentile_index])

	print(datetime.datetime.now())
	return windspeed_data_array, lat, lon


def interpolation_function(year_list, data_list):
	x = np.array(year_list)
	x_new = np.linspace(x.min(), x.max(), int((year_list[-1] - year_list[0]) + 1))
	year_data_array = np.full([data_list[0].shape[0], data_list[0].shape[1], data_list[0].shape[2], data_list[0].shape[3], x_new.shape[0]], np.nan) # order is lat, lon, threshold, percentile, years

	for lat_index in range(0, data_list[0].shape[0]):
		for lon_index in range(0, data_list[0].shape[1]):
			for threshold_index in range(0, data_list[0].shape[2]):
				for percentile_index in range(0, data_list[0].shape[3]):
					new_data_list = []
					for array in data_list:
						new_data_list.append(array[lat_index, lon_index, threshold_index, percentile_index])
					f_interp = interp1d(x, new_data_list, kind='slinear')
					y_smooth = f_interp(x_new)
					year_data_array[lat_index, lon_index, threshold_index, percentile_index, :] = y_smooth
					del new_data_list, f_interp, y_smooth
	return year_data_array, x_new


def convert_mph_to_m_s(mph_array):
	# 1 mph is 0.44704 m/s
	return mph_array * 0.44704


def get_start_end_years(warming_levels_dic, warming_level, model, experiment, ensemble):
	start_year = None
	end_year = None
	if warming_level == "historical":
		start_year = 1994
		end_year = 2014
		return start_year, end_year

	for dic in warming_levels_dic[warming_level]:
		if dic['model'] == model and dic['ensemble'] == ensemble and dic['exp'] == experiment:
			start_year = dic["start_year"]
			end_year = dic["end_year"]
			print(f"{model} {ensemble} {experiment} {warming_level} start year = {dic['start_year']} and end year = {dic['end_year']}")
			break

	if start_year is None:
		print(f"No start year found for {model} {experiment} {warming_level}.")
	return start_year, end_year


def check_in_warming_dic(model, ensemble, experiment, warming_level, warming_levels_dic):
	if warming_level == "historical":
		return True
	in_warming_dic = False
	for dic in warming_levels_dic[warming_level]:
		if dic['model'] == model and dic['ensemble'] == ensemble and dic['exp'] == experiment:
			in_warming_dic = True
	return in_warming_dic


def main():

	valid_experiments = ['ssp245', 'ssp370', 'ssp585']
	experiment = sys.argv[2] if len(sys.argv) > 2 else 'ssp370'
	if experiment not in valid_experiments:
		print(f"Unknown experiment: {experiment}. Must be one of {valid_experiments}")
		sys.exit(1)

	variant = sys.argv[3] if len(sys.argv) > 3 else 'adjusted'
	if variant not in ['adjusted', 'unadjusted']:
		print(f"Unknown variant: {variant}. Must be 'adjusted' or 'unadjusted'")
		sys.exit(1)
	output_label = 'corrected' if variant == 'adjusted' else 'uncorrected'

	mode = sys.argv[4] if len(sys.argv) > 4 else 'avg'
	if mode not in ('avg', 'max'):
		print(f"Unknown mode: {mode}. Must be 'avg' or 'max'")
		sys.exit(1)
	print(f"Obs mode: {mode}")

	warming_levels = ["historical", "warming_level_15", "warming_level_20", "warming_level_30", "warming_level_40"]

	if mode == 'max':
		out_dir = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max'
	else:
		out_dir = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds'
	# Optional: read from / write to a separate rerun directory (set WELDER_RERUN_DIR) instead of the original outputs.
	if os.environ.get('WELDER_RERUN_DIR'):
		out_dir = os.path.join(os.environ['WELDER_RERUN_DIR'], 'corrected_windspeeds_max' if mode == 'max' else 'corrected_windspeeds')
		print(f"WELDER_RERUN_DIR set: using {out_dir}")
	os.makedirs(out_dir, exist_ok=True)

	# threshold values
	thresholds_in_mph = np.arange(5, 205, 10) # wind speed from 5-200 mph, by 10s
	thresholds = convert_mph_to_m_s(thresholds_in_mph)

	# percentiles
	percentile_list = [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95]

	# open up the yml file that has the start and end year dates for the different warming levels
	with open("../cmip6_warming_levels_all_ens_1850_1900.yml", "r") as yml_file:
		warming_levels_dic = yaml.safe_load(yml_file)

	# models with both uas and vas available on Perlmutter for historical + ssp245, ssp370, ssp585
	model_list = [
		"AWI-CM-1-1-MR", "BCC-CSM2-MR", "CAMS-CSM1-0", "CAS-ESM2-0", "FGOALS-f3-L",
		"CanESM5", "CanESM5-1", "CanESM5-CanOE", "IITM-ESM", "CMCC-CM2-SR5",
		"CMCC-ESM2", "CNRM-CM6-1", "CNRM-CM6-1-HR", "CNRM-ESM2-1", "ACCESS-ESM1-5",
		"ACCESS-CM2", "EC-Earth3", "EC-Earth3-Veg", "EC-Earth3-Veg-LR", "INM-CM4-8",
		"INM-CM5-0", "IPSL-CM6A-LR", "MIROC6", "MIROC-ES2H", "MIROC-ES2L"
	]
	# if a model name is passed as a command-line argument, run only that model
	if len(sys.argv) > 1:
		target_model = sys.argv[1]
		if target_model not in model_list:
			print(f"Unknown model: {target_model}")
			sys.exit(1)
		model_list = [target_model]

	for model in model_list:
		print(model)
		if model in ["CNRM-CM6-1-HR", "MIROC6"]:
			continue

		# find historical files for this model to get the ensemble list
		corrected_files = glob.glob(os.path.join(out_dir, f'WELDER2_global_{model}_*_windspeed_{variant}_{experiment}_historical.nc'))
		if not corrected_files:
			print(f"No {variant} files found for {model}, skipping.")
			continue

		for corrected_file in corrected_files:
			# extract ensemble name from filename
			ensemble = os.path.basename(corrected_file).replace(f'WELDER2_global_{model}_', '').replace(f'_windspeed_{variant}_{experiment}_historical.nc', '')
			print(ensemble)

			# check to see if output file has already been created
			if os.path.exists(os.path.join(out_dir, f"WELDER2_global_{model}_{ensemble}_windspeed_{output_label}_{experiment}.nc")):
				continue

			warming_levels_windspeed_data_list = []
			warming_levels_used_list = []
			year_list = []

			for warming_level in warming_levels:
				print(warming_level)
				in_warming_dic = check_in_warming_dic(model=model, ensemble=ensemble, experiment=experiment, warming_level=warming_level, warming_levels_dic=warming_levels_dic)

				if in_warming_dic:
					start_year, end_year = get_start_end_years(warming_levels_dic=warming_levels_dic, warming_level=warming_level, model=model, experiment=experiment, ensemble=ensemble)

					if start_year is None:
						continue

					mid_point_year = int((start_year + end_year) / 2)
					print(f"start year = {start_year}, end year = {end_year}, mid-point year = {mid_point_year}")

					# load NetCDF for this warming level
					corrected_nc = os.path.join(out_dir, f'WELDER2_global_{model}_{ensemble}_windspeed_{variant}_{experiment}_{warming_level}.nc')
					if not os.path.exists(corrected_nc):
						print(f"File not found: {corrected_nc}, skipping warming level.")
						continue

					ds = xr.open_dataset(corrected_nc)
					windspeed_da = ds['windspeed']
					lat = ds['latitude'].values
					lon = ds['longitude'].values

					# reshape from flat (time, lat, lon) to (year, month, day=31, lat, lon)
					windspeed_year_month_day = reshape_to_year_month_day(windspeed_da, start_year, end_year)
					print(f"windspeed_year_month_day shape = {windspeed_year_month_day.shape}")
					ds.close()

					# calculate exceedance days
					print("Calculating wind speed exceedance days...")
					windspeed_data_array, lat_array, lon_array = calc_windspeed_exceedance_days(
						thresholds=thresholds, percentile_list=percentile_list,
						lat=lat, lon=lon, windspeed_array=windspeed_year_month_day)

					year_list.append(mid_point_year)
					warming_levels_windspeed_data_list.append(windspeed_data_array)
					warming_levels_used_list.append(warming_level)
					del windspeed_year_month_day, windspeed_data_array

			if len(warming_levels_windspeed_data_list) > 1:
				print(f"year list = {year_list}")
				windspeed_array_smooth, years = interpolation_function(year_list=year_list, data_list=warming_levels_windspeed_data_list)

				windspeed_days_data = xr.Dataset(
					{'windspeed_days': (["latitude", "longitude", "threshold", "percentile", "time"], windspeed_array_smooth)},
					coords={"latitude": lat_array, "longitude": lon_array, "threshold": thresholds_in_mph, "percentile": percentile_list, "time": years})
				windspeed_days_data.to_netcdf(os.path.join(out_dir, f"WELDER2_global_{model}_{ensemble}_windspeed_{output_label}_{experiment}.nc"))

				np.save(os.path.join(out_dir, f"{model}_{ensemble}_{experiment}_windspeed_{output_label}_warming_levels_years"), np.array([warming_levels_used_list, year_list]))


if __name__ == '__main__':
	main()
