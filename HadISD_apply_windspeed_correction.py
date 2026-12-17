import os
import re
import glob
import csv
import pickle
import sys
import numpy as np
import xarray as xr
import yaml
import xsdba
import geopandas as gpd
from shapely.geometry import Point
from scipy import stats
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
# import cartopy.crs as ccrs
# import cartopy.feature as cfeature
# from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

# open a csv file and save it as a dictionary where the keys are the column headers, and the values for each key are lists
def open_csv_file(csv_file):
	f = open(csv_file, 'rt', encoding="utf-8-sig") # need to open the file as a text file an encode to "utf-8-sig" so it can read the file in properly
	reader = csv.reader(f)
	headers = next(reader, None)
	# print(headers)

	column = {}
	for h in headers:
		column[h] = []

	for row in reader:
		for h, v in zip(headers, row):
			column[h].append(v)

	return column


def make_single_pdf_plot(hadisd_wind_list, model_wind_list, model_wind_list_adjusted, model, station, lat, lon, start_year, end_year):
	""" Create a single PDF plot of the AR and AR-ETC historical and future variable lists.

	Keyword arguments:
    ar_hist_list -- AR historical list
    ar_fut_list -- AR future list
    ar_etc_hist_list -- AR-ETC historical list
    ar_etc_fut_list -- AR-ETC future list
	"""

	# plot information
	fig, ax = plt.subplots()

	# create density function
	hadisd_kde_function = stats.gaussian_kde(hadisd_wind_list)
	model_kde_function = stats.gaussian_kde(model_wind_list)
	model_adjusted_kde_function = stats.gaussian_kde(model_wind_list_adjusted)
	
	# these are the values over wich your kernel will be evaluated
	hadisd_dist_space = np.linspace(min(hadisd_wind_list), max(hadisd_wind_list), 1000)
	model_dist_space = np.linspace(min(model_wind_list), max(model_wind_list), 1000)
	model_adjusted_dist_space = np.linspace(min(model_wind_list_adjusted), max(model_wind_list_adjusted), 1000)
	
	ax.plot(hadisd_dist_space, hadisd_kde_function(hadisd_dist_space), color = 'black', label='HadISD')
	ax.plot(model_dist_space, model_kde_function(model_dist_space), color = 'orange', label=model)
	ax.plot(model_adjusted_dist_space, model_adjusted_kde_function(model_adjusted_dist_space), color = 'green', label=f"{model} adjusted")
	
	# ax.set_xscale('log')
	ax.legend(loc='best', fontsize='small', frameon=False)
	
	ax.set_xlabel('daily windspeed (m $s^{-1}$)')
	# ax.set_xlim(-10, 10) 
	# ax.set_ylim(0, 0.45)
	ax.set_ylabel('probability density')
	
	# ax.ticklabel_format(axis='x', style='scientific')
	# ax.xaxis.set_major_formatter(FormatStrFormatter('%.1e'))
	ax.set_title(f"{model} {np.round(lat, decimals=1)}, {np.round(lon, decimals=1)}; HadISD {station} from {start_year}-{end_year}")
	# ax.text(-.15, 1.01, '(b)', color='black', fontsize = 16, bbox=dict(facecolor='none', edgecolor='none'), transform=ax.transAxes) # transAxes = axis coordinated where (0,0) is the bottom left and (1,1) is the top right
				
	plt.show()
	# fig.savefig(f'CCCA5_{variable}_ar_ar_etc_PDF.pdf', bbox_inches='tight')
	
	return None		


# Get CMIP6 files from the flat scratch directory structure used for models where
# uas/vas are not available in the shared Perlmutter directory.
# Flat structure: {scratch_base}/{variable}/{model}/{variable}_day_{model}_{experiment}_{ensemble}_*.nc
# Returns the same dict format as get_cmip6_files, or None if no valid ensembles found.
def get_cmip6_files_scratch(scratch_base_dir, model, experiment):
	uas_dir = os.path.join(scratch_base_dir, 'uas', model)
	vas_dir = os.path.join(scratch_base_dir, 'vas', model)

	if not os.path.exists(uas_dir) or not os.path.exists(vas_dir):
		print(f"No scratch data found for {model}.")
		return None

	ensemble_re = re.compile(r'(r\d+i\d+p\d+f\d+)')

	def group_by_ensemble(files):
		groups = {}
		for f in files:
			m = ensemble_re.search(os.path.basename(f))
			if m:
				groups.setdefault(m.group(1), []).append(f)
		return groups

	hist_uas = group_by_ensemble(sorted(glob.glob(os.path.join(uas_dir, f'uas_day_{model}_historical_*.nc'))))
	hist_vas = group_by_ensemble(sorted(glob.glob(os.path.join(vas_dir, f'vas_day_{model}_historical_*.nc'))))
	fut_uas  = group_by_ensemble(sorted(glob.glob(os.path.join(uas_dir, f'uas_day_{model}_{experiment}_*.nc'))))
	fut_vas  = group_by_ensemble(sorted(glob.glob(os.path.join(vas_dir, f'vas_day_{model}_{experiment}_*.nc'))))

	file_dic = {}
	for ensemble in hist_uas:
		if ensemble in hist_vas and ensemble in fut_uas and ensemble in fut_vas:
			file_dic[ensemble] = {
				'historical': {'uas': hist_uas[ensemble], 'vas': hist_vas[ensemble]},
				experiment:   {'uas': fut_uas[ensemble],  'vas': fut_vas[ensemble]},
			}

	if not file_dic:
		print(f"No valid ensemble members found in scratch for {model}.")
		return None

	return file_dic


# Get the CMIP6 files for the historical and experiment runs using the Perlmutter shared
# directory structure: {base}/{institution}/{model}/{experiment}/{ensemble}/day/{variable}/{grid}/{version}/*.nc
# Returns a file dictionary where keys are ensemble members and values are dicts with keys
# "historical" and experiment, each containing {"uas": [full_paths], "vas": [full_paths]}.
# Returns None if no valid ensemble members are found.
def get_cmip6_files(hist_base_dir, scenario_base_dir, institution, model, experiment):

	hist_model_dir = os.path.join(hist_base_dir, institution, model, 'historical')
	fut_model_dir  = os.path.join(scenario_base_dir, institution, model, experiment)

	if not os.path.exists(hist_model_dir):
		print(f"No historical directory for {model}.")
		return None
	if not os.path.exists(fut_model_dir):
		print(f"No {experiment} directory for {model}.")
		return None

	hist_ensembles = sorted([e for e in os.listdir(hist_model_dir) if os.path.isdir(os.path.join(hist_model_dir, e))])
	fut_ensembles  = sorted([e for e in os.listdir(fut_model_dir)  if os.path.isdir(os.path.join(fut_model_dir,  e))])

	file_dic = {}
	for ensemble in hist_ensembles:
		if ensemble not in fut_ensembles:
			continue
		hist_uas_dir = os.path.join(hist_model_dir, ensemble, 'day', 'uas')
		hist_vas_dir = os.path.join(hist_model_dir, ensemble, 'day', 'vas')
		fut_uas_dir  = os.path.join(fut_model_dir,  ensemble, 'day', 'uas')
		fut_vas_dir  = os.path.join(fut_model_dir,  ensemble, 'day', 'vas')

		if not all(os.path.exists(d) for d in [hist_uas_dir, hist_vas_dir, fut_uas_dir, fut_vas_dir]):
			continue

		hist_uas_files = sorted(glob.glob(os.path.join(hist_uas_dir, '**', '*.nc'), recursive=True))
		hist_vas_files = sorted(glob.glob(os.path.join(hist_vas_dir, '**', '*.nc'), recursive=True))
		fut_uas_files  = sorted(glob.glob(os.path.join(fut_uas_dir,  '**', '*.nc'), recursive=True))
		fut_vas_files  = sorted(glob.glob(os.path.join(fut_vas_dir,  '**', '*.nc'), recursive=True))

		if hist_uas_files and hist_vas_files and fut_uas_files and fut_vas_files:
			file_dic[ensemble] = {
				'historical': {'uas': hist_uas_files, 'vas': hist_vas_files},
				experiment:   {'uas': fut_uas_files,  'vas': fut_vas_files}
			}

	if not file_dic:
		print(f"No valid ensemble members found for {model}.")
		return None

	return file_dic


def check_ensemble_intersection(uas_file_dic, vas_file_dic):
	new_uas_file_dic = {}
	new_vas_file_dic = {}
	for tas_ensemble in uas_file_dic:
		for vas_ensemble in vas_file_dic:
			if tas_ensemble == vas_ensemble:
				if tas_ensemble in new_uas_file_dic.keys():
					pass
				else:
					new_uas_file_dic[tas_ensemble] = uas_file_dic[tas_ensemble]
				if vas_ensemble in new_vas_file_dic.keys():
					pass
				else:
					new_vas_file_dic[vas_ensemble] = vas_file_dic[vas_ensemble]

	return new_uas_file_dic, new_vas_file_dic


# check to see if a model, ensemble, and experiment are in the warming level dic (from the yml file).
# If the model, ensemble, and experiment are in the dic, then set in_warming_dic to True. Return in_warming_dic.
def check_in_warming_dic(model, ensemble, experiment, warming_level, warming_levels_dic):
	if warming_level == "historical" or warming_level.startswith("calendar_"):  # calendar_YYYY_YYYY = direct calendar window, not in the YAML
		return True
	in_warming_dic = False
	# loop through the warming level dic for the passed warming level (e.g. warming_level_15)
	for dic in warming_levels_dic[warming_level]:
		# print(dic)
		if dic['model'] == model and dic['ensemble'] == ensemble and dic['exp'] == experiment:
			in_warming_dic = True
	return in_warming_dic


def get_start_end_years(warming_levels_dic, warming_level, model, experiment, ensemble):
	start_year = None
	end_year = None
	if warming_level == "historical":
		start_year = 1994
		end_year = 2014
		return start_year, end_year
	if warming_level.startswith("calendar_"):  # e.g. calendar_2041_2060 -> (2041, 2060), a direct calendar window
		_, y0, y1 = warming_level.split("_")
		return int(y0), int(y1)

	for dic in warming_levels_dic[warming_level]:
		if dic['model'] == model and dic['ensemble'] == ensemble and dic['exp'] == experiment:
			start_year = dic["start_year"]
			end_year = dic["end_year"]
			print(f"{model} {ensemble} {experiment} {warming_level} start year = {dic['start_year']} and end year = {dic['end_year']}")
			break

	if start_year == None:
		print(f"No start year found for {model} {experiment} {warming_level}.")
		return start_year, end_year

	return start_year, end_year 


	
# Load CMIP6 data from a list of full file paths. Filters to files overlapping
# [start_year, end_year], concatenates, and returns the variable cropped to the
# CONUS region (lat 21-52, lon 233-295) along with lat and lon arrays.
def load_cmip6_data(file_list, variable_type, start_year, end_year):
	# filter to files that overlap the requested time period
	filtered = []
	for filepath in file_list:
		fname = os.path.basename(filepath)
		file_start_year = int(fname[-20:-16])
		file_end_year = int(fname[-11:-7])
		if (file_end_year < start_year) or (file_start_year > end_year):
			continue
		filtered.append(filepath)

	if not filtered:
		return None, None, None

	# open and concatenate
	dataset_list = [xr.open_dataset(f) for f in filtered]
	print("concatenating...")
	tot_dataset = xr.concat(dataset_list, dim='time')
	del dataset_list
	print("done")

	var = tot_dataset[variable_type]
	print("time slicing")
	var = var.sel(time=slice(str(start_year)+'-01', str(end_year)+'-12'), lat=slice(21,52), lon=slice(233,295))
	print("done")
	print(f"var shape = {var.shape}")

	return var, var.lat.values, var.lon.values


# This function calculates the great circle distance between two lat/lon points. 
# The function takes the two sets lat/lon points as parameters and returns the distance in km. 
def great_circle_dist_km(lon1, lat1, lon2, lat2):
	# switch degrees to radians
	lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
	dlon = lon2 - lon1
	dlat = lat2 - lat1

	a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2 # note that everything was already switched to radians a few lines above
	c = 2 * np.arcsin(np.sqrt(a))
	dist_km = 6371. * c # 6371 is the radius of the Earth in km

	return dist_km

def open_hadisd_file(station, start_year, end_year):
	data = xr.open_dataset(f"/pscratch/sd/e/ebercosh/HadISD/hadisd.3.4.3.2025f_19310101-20250829_{station}.nc")
	# check to see if the start and end year of the dataset is within 1980-2014 (e.g. there was a station with data from 1942-1971)
	if (data.time.isel(time=0).dt.year.item() > end_year) or (data.time.isel(time=-1).dt.year.item() < start_year):
		return None, None
	# windspeed
	windspeeds = data.windspeeds # 10m m/s
	# crop in time
	windspeeds_crop = windspeeds.sel(time=slice(f'{start_year}-01-01',f'{end_year}-12-31'))
	# print(windspeeds_crop.time[0])
	# print(windspeeds_crop.time[-1])
	# replace all occurances of -2e30 with a nan
	windspeeds_crop[windspeeds_crop == -2e30] = np.nan
	if np.isnan(windspeeds_crop).all():
		return None, None
	# daily average
	windspeeds_daily_avg = windspeeds_crop.resample(time="1D").mean()
	# print(f"daily average windspeed = {windspeeds_daily_avg}")
	# daily maximum
	windspeeds_daily_max = windspeeds_crop.resample(time="1D").max()
	# print(f"maximum avreage windspeed = {windspeeds_daily_max}")

	return windspeeds_daily_avg, windspeeds_daily_max

def average_hadisd_stations(windspeed_list, start_year, end_year):
	updated_windspeed_list = []
	updated_start_time_list = []
	updated_end_time_list = []
	updated_times = True
	times = np.arange(datetime(int(start_year),1,1,0), datetime(int(end_year)+1,1,1,0), timedelta(days=1)).astype(datetime)
	print(times.shape)

	first_index_list = []
	last_index_list = []

	print(f"model start year = {start_year}, end year = {end_year}")
	for windspeed_time_series in windspeed_list:
		print(f"HadISD start year = {windspeed_time_series.time[0].dt.year.values}, end year = {windspeed_time_series.time[-1].dt.year.values}")
		updated_start_year = start_year
		updated_end_year = end_year
		updated_start_month = 1
		updated_end_month = 12
		updated_start_day = 1
		updated_end_day = 31
		# check to see if HadISD station data does not cover the entire model time period
		if f"{windspeed_time_series.time[0].dt.year.values}-0{windspeed_time_series.time[0].dt.month.values}-0{windspeed_time_series.time[0].dt.day.values}" != f"{start_year}-01-01" \
			or f"{windspeed_time_series.time[-1].dt.year.values}-{windspeed_time_series.time[-1].dt.month.values}-{windspeed_time_series.time[-1].dt.day.values}" != f"{end_year}-12-31":								
		# if (windspeed_time_series.time[0].dt.year.values != start_year) or (windspeed_time_series.time[-1].dt.year.values != end_year):
			print("HadISD does not cover entire model time period.")
			print(f"start year = {start_year}, first HadISD time = {windspeed_time_series.time[0].dt.year.values}-{windspeed_time_series.time[0].dt.month.values}-{windspeed_time_series.time[0].dt.day.values}")
			print(f"end year = {end_year}, last HadISD time = {windspeed_time_series.time[-1].dt.year.values}-{windspeed_time_series.time[-1].dt.month.values}-{windspeed_time_series.time[-1].dt.day.values}")
			
			start_index = np.where(times == datetime(windspeed_time_series.time[0].dt.year.values, windspeed_time_series.time[0].dt.month.values, windspeed_time_series.time[0].dt.day.values,0))
			print(f"start time = {times[start_index]}")
			stop_index = np.where(times == datetime(windspeed_time_series.time[-1].dt.year.values, windspeed_time_series.time[-1].dt.month.values, windspeed_time_series.time[-1].dt.day.values,0))
			print(f"stop time = {times[stop_index]}")
			print(f"start index = {start_index[0][0]}")
			print(f"stop index = {stop_index[0][0]}")
			print(f"times shape = {times.shape[0]}")
			first_index_list.append(start_index[0][0])
			last_index_list.append(stop_index[0][0])
			windspeed_time_series_nans = np.full((times.shape[0]), np.nan)
			print(f"windspeed_time_series_nans shape = {windspeed_time_series_nans.shape}")
			if stop_index[0][0] == times.shape[0]-1:
				windspeed_time_series_nans[start_index[0][0]:] = windspeed_time_series
			else:
				# print(windspeed_time_series.shape)
				windspeed_time_series_nans[start_index[0][0]:stop_index[0][0]+1] = windspeed_time_series

			updated_windspeed_list.append(windspeed_time_series_nans)

			# update updated_start_year and/or updated_end_year
			# if windspeed_time_series.time[0].dt.year.values > updated_start_year:
			# updated_start_year = windspeed_time_series.time[0].dt.year.values
			# updated_start_month = windspeed_time_series.time[0].dt.month.values
			# updated_start_day = windspeed_time_series.time[0].dt.day.values
			# if windspeed_time_series.time[-1].dt.year.values < updated_end_year:
			# updated_end_year = windspeed_time_series.time[-1].dt.year.values
			# updated_end_month = windspeed_time_series.time[-1].dt.month.values
			# updated_end_day = windspeed_time_series.time[-1].dt.day.values

			# append the start and end year for the current station to the appropriate list
			updated_start_time_list.append(windspeed_time_series.time[0])
			updated_end_time_list.append(windspeed_time_series.time[-1])
			del start_index, stop_index

		else:
			updated_windspeed_list.append(windspeed_time_series)
			updated_times = False # set to false because at least one station has the same times as the model

	# check to see if no station covers the entire time period
	first_index = None
	last_index = None
	if updated_times:	
		print(f"first_index_list = {first_index_list}")
		print(f"last_index_list = {last_index_list}")
		# check to see if new indices were set for the first and/or last index
		if 0 not in first_index_list:
			first_index = int(np.amin(first_index_list))
			print(f"first_index = {first_index}")
			updated_start_year = times[first_index].year
			updated_start_month = times[first_index].month
			updated_start_day = times[first_index].day
		# else:
		# 	first_index = None
		if times.shape[0]-1 not in last_index_list:
			last_index = int(np.amax(last_index_list))
			print(f"last_index = {last_index}")
			updated_end_year = times[last_index].year
			updated_end_month = times[last_index].month
			updated_end_day = times[last_index].day
		# else:
		# 	last_index = None

	# if there is a new first or last index, then crop the windspeed data to exclude nans
	if first_index or last_index:
		new_updated_windspeed_list = []
		for windspeeds_array in updated_windspeed_list:
			if first_index and last_index:
				new_updated_windspeed_list.append(windspeeds_array[first_index:last_index+1])
			elif first_index:
				new_updated_windspeed_list.append(windspeeds_array[first_index:])
			elif last_index:
				new_updated_windspeed_list.append(windspeeds_array[0:last_index+1])
		del updated_windspeed_list
		updated_windspeed_list = new_updated_windspeed_list

	updated_windspeed_list_masked = np.ma.masked_invalid(np.array(updated_windspeed_list))
	print(updated_windspeed_list_masked.shape)
	windspeed_station_avg = np.ma.mean(updated_windspeed_list_masked, axis=0)
	print(windspeed_station_avg.shape)
	print(f"Are there nans? {np.isnan(windspeed_station_avg).any()}")
	print(f"start time = {updated_start_year}-{updated_start_month}-{updated_start_day}")
	print(f"end time = {updated_end_year}-{updated_end_month}-{updated_end_day}")

	# return numpy array with days where every station is missing set to NaN, and the updated start and end years, months, and days.
	# NOTE: do NOT return windspeed_station_avg.data here (it is 0.0, not NaN, where all stations are masked). Fixed 2026-11-18.
	return np.ma.filled(windspeed_station_avg, np.nan), updated_start_year, updated_end_year, updated_start_month, updated_end_month, updated_start_day, updated_end_day 
	




def main():

	file_dic = open_csv_file('hadisd_station_info_v343_2025f.csv') # HadISD station name and lat/lon information

	# United States shape file (includes Hawaii and Alaska)
	conus_gdf = gpd.read_file("../cb_2018_us_nation_20m.shp")
	# print(conus_gdf)
	# fig, ax = plt.subplots(1, 1, figsize=(10, 8))
	# conus_gdf.plot(ax=ax, color='lightgray', edgecolor='black')
	# plt.show()
	
	valid_experiments = ['ssp245', 'ssp370', 'ssp585']
	experiment = sys.argv[2] if len(sys.argv) > 2 else 'ssp370'
	if experiment not in valid_experiments:
		print(f"Unknown experiment: {experiment}. Must be one of {valid_experiments}")
		sys.exit(1)

	mode = sys.argv[3] if len(sys.argv) > 3 else 'avg'
	if mode not in ('avg', 'max'):
		print(f"Unknown mode: {mode}. Must be 'avg' or 'max'")
		sys.exit(1)
	print(f"Obs mode: {mode}")

	warming_levels = ["historical", "warming_level_15", "warming_level_20", "warming_level_30", "warming_level_40"]
	# Optional: apply only one direct calendar window (e.g. WELDER_EXTRA_WINDOW=calendar_2041_2060) instead of the warming-level windows.
	if os.environ.get('WELDER_EXTRA_WINDOW'):
		warming_levels = [os.environ['WELDER_EXTRA_WINDOW']]
		print(f"WELDER_EXTRA_WINDOW set: applying only {warming_levels}")
	# warming_level = "warming_level_15" # "warming_level_10" "warming_level_15" "warming_level_20" "warming_level_30" "warming_level_40"

	if mode == 'max':
		out_dir = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds_max'
	else:
		out_dir = '/pscratch/sd/e/ebercosh/WELDER2/corrected_windspeeds'
	# Optional: write to (and read mapping factors from) a separate rerun directory instead of the original outputs.
	# Set WELDER_RERUN_DIR=/pscratch/sd/e/ebercosh/WELDER2/rerun_2026-11 to use it.
	rerun_dir = os.environ.get('WELDER_RERUN_DIR')
	if rerun_dir:
		out_dir = os.path.join(rerun_dir, 'corrected_windspeeds_max' if mode == 'max' else 'corrected_windspeeds')
		print(f"WELDER_RERUN_DIR set: output -> {out_dir}")
	os.makedirs(out_dir, exist_ok=True)

	# Perlmutter shared CMIP6 directories
	hist_base_dir     = "/global/cfs/projectdirs/m3522/cmip6/CMIP6/CMIP"
	scenario_base_dir = "/global/cfs/projectdirs/m3522/cmip6/CMIP6/ScenarioMIP"

	# scratch directory for models whose uas/vas are not in the shared Perlmutter dir
	scratch_base  = "/pscratch/sd/e/ebercosh/CMIP6"
	scratch_models = set()

	# EC-Earth3 and EC-Earth3-Veg: Perlmutter's shared mirror only has stale/retracted CMIP6
	# versions for these two models (confirmed against ESGF, 2026-07-14). Read the fresh,
	# current (v20200425) data downloaded from ESGF instead, for these two models only.
	ec_earth_models        = {"EC-Earth3", "EC-Earth3-Veg"}
	ec_earth_hist_base     = "/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/CMIP"
	ec_earth_scenario_base = "/pscratch/sd/e/ebercosh/EC-Earth_ESGF_download/ScenarioMIP"

	# IPSL-CM6A-LR: Perlmutter's shared mirror is missing uas/vas for ssp245 (r1i1p1f1 vas,
	# r5i1p1f1 uas+vas) and ssp585 (r1i1p1f1 uas+vas) (confirmed against ESGF, 2026-07-16).
	# ssp370 is unaffected and keeps using the normal Perlmutter dir. Historical is complete
	# on Perlmutter for both members, so only scenario_base_dir is overridden.
	ipsl_scenario_override_experiments = {"ssp245", "ssp585"}
	ipsl_scenario_base = "/pscratch/sd/e/ebercosh/IPSL_ESGF_download/ScenarioMIP"

	# CNRM-CM6-1: Perlmutter's shared mirror is missing at least one of uas/vas for every
	# ssp245 ensemble member (r1-r6i1p1f2) (confirmed against ESGF, 2026-07-16). ssp370/ssp585
	# are unaffected. Historical is complete on Perlmutter, so only scenario_base_dir is overridden.
	cnrm_cm6_1_scenario_override_experiments = {"ssp245"}
	cnrm_cm6_1_scenario_base = "/pscratch/sd/e/ebercosh/CNRM-CM6-1_ESGF_download/ScenarioMIP"

	# institution mapping for the 25 models with uas+vas in historical + all three SSP scenarios
	institution_map = {
		"AWI-CM-1-1-MR":    "AWI",
		"BCC-CSM2-MR":      "BCC",
		"CAMS-CSM1-0":      "CAMS",
		"CAS-ESM2-0":       "CAS",
		"FGOALS-f3-L":      "CAS",
		"CanESM5":          "CCCma",
		"CanESM5-1":        "CCCma",
		"CanESM5-CanOE":    "CCCma",
		"IITM-ESM":         "CCCR-IITM",
		"CMCC-CM2-SR5":     "CMCC",
		"CMCC-ESM2":        "CMCC",
		"CNRM-CM6-1":       "CNRM-CERFACS",
		"CNRM-CM6-1-HR":    "CNRM-CERFACS",
		"CNRM-ESM2-1":      "CNRM-CERFACS",
		"ACCESS-ESM1-5":    "CSIRO",
		"ACCESS-CM2":       "CSIRO-ARCCSS",
		"EC-Earth3":        "EC-Earth-Consortium",
		"EC-Earth3-Veg":    "EC-Earth-Consortium",
		"EC-Earth3-Veg-LR": "EC-Earth-Consortium",
		"INM-CM4-8":        "INM",
		"INM-CM5-0":        "INM",
		"IPSL-CM6A-LR":     "IPSL",
		"MIROC6":           "MIROC",
		"MIROC-ES2H":       "MIROC",
		"MIROC-ES2L":       "MIROC",
	}

	# open up the yml file that has the start and end year dates for the different warming levels
	with open("../cmip6_warming_levels_all_ens_1850_1900.yml", "r") as yml_file:
		warming_levels_dic = yaml.safe_load(yml_file)

	# models with uas+vas available on Perlmutter for historical + ssp245, ssp370, ssp585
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
	# loop through the models in the model list
	for model in model_list:
		print(model)
		if model in ["CNRM-CM6-1-HR", "MIROC6"]:
			continue
		institution = institution_map[model]
		if model in scratch_models:
			file_dic_model = get_cmip6_files_scratch(scratch_base_dir=scratch_base, model=model, experiment=experiment)
		elif model in ec_earth_models:
			file_dic_model = get_cmip6_files(hist_base_dir=ec_earth_hist_base, scenario_base_dir=ec_earth_scenario_base, institution=institution, model=model, experiment=experiment)
		elif model == "IPSL-CM6A-LR" and experiment in ipsl_scenario_override_experiments:
			file_dic_model = get_cmip6_files(hist_base_dir=hist_base_dir, scenario_base_dir=ipsl_scenario_base, institution=institution, model=model, experiment=experiment)
		elif model == "CNRM-CM6-1" and experiment in cnrm_cm6_1_scenario_override_experiments:
			file_dic_model = get_cmip6_files(hist_base_dir=hist_base_dir, scenario_base_dir=cnrm_cm6_1_scenario_base, institution=institution, model=model, experiment=experiment)
		else:
			file_dic_model = get_cmip6_files(hist_base_dir=hist_base_dir, scenario_base_dir=scenario_base_dir, institution=institution, model=model, experiment=experiment)
		if not file_dic_model:
			continue

		for ensemble in file_dic_model: # loop through ensembles
			print(ensemble)
			if all(os.path.exists(os.path.join(out_dir, f"WELDER2_global_{model}_{ensemble}_windspeed_adjusted_{experiment}_{wl}.nc")) for wl in warming_levels):
				print(f"Skipping {model} {ensemble} - all output files already exist")
				continue
			pkl_suffix = '_max' if mode == 'max' else ''
			pkl_path = f'mapping_factors_multiplicative_filled_{model}_{ensemble}{pkl_suffix}.pkl'
			if rerun_dir:
				pkl_path = os.path.join(rerun_dir, 'mapping_factors', pkl_path)
			if not os.path.exists(pkl_path):
				print(f"No filled mapping factors found for {model} {ensemble}, skipping.")
				continue
			with open(pkl_path, 'rb') as file:
				mapping_factor_array = pickle.load(file)
			warming_levels_windspeed_data_list = []
			warming_levels_used_list = []
			year_list = []
			for warming_level in warming_levels: # loop through the warming levels
				print(warming_level)
				# check to see if the model/ensemble/experiment are in the warming level dictionary
				in_warming_dic = check_in_warming_dic(model=model, ensemble=ensemble, experiment=experiment, warming_level=warming_level, warming_levels_dic=warming_levels_dic)

				if in_warming_dic or warming_level == "historical": # if the yml file has an entry for the current model/ensemble/experiment
					# get the start and end year for the model, experiment (ssp), and the warming level
					# this returns None if the model/experiment/warming level combination does not exist (e.g. for some of the best case scenarios
					# there may not be a warming_level_40)
					start_year, end_year = get_start_end_years(warming_levels_dic=warming_levels_dic, warming_level=warming_level, model=model, experiment=experiment, ensemble=ensemble)

					if start_year: # if the model/ensemble/experiment/warming level combination exists (start_year is not None)
						print(f"start year = {start_year}, end year = {end_year}")
						# calculate the midpoint of the year range, this will be the year used for the model/experiment/warming level 
						# e.g. model X for sspX is at year 20XX for 2.0 degrees warming over preindustrial levels
						mid_point_year = int((start_year+end_year)/2) 
						# print(f"mid-point of start and end years = {mid_point_year}")

						# select historical or future files depending on warming level
						period_key = "historical" if warming_level == "historical" else experiment
						uas, lat, lon = load_cmip6_data(file_list=file_dic_model[ensemble][period_key]["uas"], variable_type="uas", start_year=start_year, end_year=end_year)
						vas, lat, lon = load_cmip6_data(file_list=file_dic_model[ensemble][period_key]["vas"], variable_type="vas", start_year=start_year, end_year=end_year)

						print(f"uas lat = {lat}")
						print(f"uas lon = {lon}")

						# if vas_year_month_day or uas_year_month_day are None, there was a problem getting the data loaded, so continue
						if uas is None or vas is None:
							continue
						
						# calculate model windspeed
						if uas.time.size != vas.time.size:  # xarray would silently drop the years missing from one component
							raise RuntimeError(f"{model} {ensemble} {experiment} {warming_level}: uas has {uas.time.size} days but vas has {vas.time.size} (a year is missing from one component)")
						windspeed_model = np.sqrt(np.square(uas)+np.square(vas)) # units m/s
						print("model windspeed shape =", windspeed_model.shape) # order is time (days), lat, lon

						# Start from the uncorrected wind speed everywhere. Grid cells outside CONUS,
						# or CONUS cells without a usable mapping factor, retain this uncorrected
						# value (per Methods 3.5) instead of being left as NaN -- NaN silently becomes
						# 0 exceedance days downstream, which had been corrupting non-CONUS/coastal
						# cells in the corrected output (see project notes, found 2026-07-20).
						windspeed_adjusted_array = windspeed_model.values.copy()
						print("windspeed_adjusted_array shape =", windspeed_adjusted_array.shape)

						# mapping_factor_array already loaded at ensemble level

						# loop through the model's lat/lon points
						for lat_index in range(0,windspeed_model.shape[1]):
							for lon_index in range(0,windspeed_model.shape[2]):
								# Create a shapely Point object (longitude, latitude)
								point = Point(uas.lon[lon_index].values-360, uas.lat[lat_index].values)
								# check to see if point is in the USA and if it's not, continue to the next grid point
								if not conus_gdf.contains(point).any():
									continue

								ds = mapping_factor_array[lat_index][lon_index]
								if isinstance(ds, int) and ds == 0:
									continue
								if float(ds['af'].min()) < 0.01:
									continue
								QM = xsdba.EmpiricalQuantileMapping.from_dataset(ds)
								model_data_adjust = QM.adjust(windspeed_model[:,lat_index,lon_index], extrapolation="constant", interp="nearest")
								windspeed_adjusted_array[:,lat_index,lon_index] = model_data_adjust

						windspeed_data = xr.Dataset({'windspeed': (["time","latitude","longitude"], windspeed_model.values)},\
							coords={"time": windspeed_model.time.values, "latitude": lat, "longitude": lon})
						windspeed_data.to_netcdf(os.path.join(out_dir, f"WELDER2_global_{model}_{ensemble}_windspeed_unadjusted_{experiment}_{warming_level}.nc"))

						windspeed_adjusted_data = xr.Dataset({'windspeed': (["time","latitude","longitude"], windspeed_adjusted_array)},\
							coords={"time": windspeed_model.time.values, "latitude": lat, "longitude": lon})
						windspeed_adjusted_data.to_netcdf(os.path.join(out_dir, f"WELDER2_global_{model}_{ensemble}_windspeed_adjusted_{experiment}_{warming_level}.nc"))

						

if __name__ == '__main__':
	main()