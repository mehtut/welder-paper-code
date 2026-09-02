import os
from netCDF4 import Dataset
import numpy as np
import xarray as xr
import matplotlib as mpl
import datetime
import pickle
import yaml
from scipy.interpolate import interp1d
from scipy.stats import percentileofscore



# Get the CMIP6 files for the historical and experiment runs. This function takes the base directory of the CMIP6 files,
# the variable type, the model, and the experiment (e.g. ssp585). The function returns a file dictionary where the keys 
# are ensemble members, and the values are dictionaries with keys of historical and experiment. The values of those
# dictionaries are lists of the files. 
def get_cmip6_files(cmip6_base_dir, variable_type, model, experiment):

	all_historical_files = []
	all_future_files = []

	for root, dirs, files in os.walk(os.path.join(cmip6_base_dir, variable_type, model)): 
		for file in files:
			if "historical" in file:
				all_historical_files.append(file)
			elif experiment in file:
				all_future_files.append(file)

	# check to see if either all_historical_files or all_future_files are empty
	# if one is empty, then the current model does not have both historical and future files
	# return None
	if not all_historical_files:
		print(f"No historical files for {model}.")
		return None
	elif not all_future_files:
		print(f"No future files for {model}.")
		return None

	file_dic = {} # dictionary to hold file lists

	# loop through the historical files
	for hist_file in all_historical_files:
		ensemble = hist_file.split("historical_")[-1].split("_g")[0] # get the current ensemble member
		# loop through the future files
		for fut_file in all_future_files:
			# check to see if fut_file is the same ensemble member
			if ensemble in fut_file:
				# check to see if the ensemble member is already a key in the dictionary
				if ensemble in file_dic.keys(): # the ensemble member is a key
					# prevent appending the same file name multiple times
					if hist_file in file_dic[ensemble]["historical"]: # the hist file is already in the list
						pass # do nothing
					else: # the hist file is not in the list, so append it
						file_dic[ensemble]["historical"].append(hist_file)
					if fut_file in file_dic[ensemble][experiment]: # the fut file is already in the list
						pass # do nothing
					else: # the fut file is not in the list, so append it
						file_dic[ensemble][experiment].append(fut_file)
				else: # the ensemble member is not a key in the dictionary
					# create a key for the ensemble member; its value is a dictionary with historical and the experiment as keys
					# and lists of the file names as values
					file_dic[ensemble] = {
						"historical" : [hist_file],
						experiment : [fut_file]
					}
					
	# return the file_dic 				
	return file_dic

	
# Load the CMIP6 data for the model, ensemble, historical and future data. This function takes as parameters the base directory,
# the variable type, the model, a list of historical and future files, and the start and end year based on the warming level.
# The function returns an array ordered years (should be 20), months (12), days (31, last days will be nans for some months), lat, lon.
# The function also returns the lat and lon as numpy arrays.	
def load_cmip6_data(cmip6_base_dir, variable_type, model, hist_file_list, fut_file_list, start_year, end_year):
	# print(hist_file_list)
	# print(fut_file_list)
	# only keep the historical and future files that contains the start and end years
	updated_hist_file_list = []
	updated_fut_file_list = []
	for hist_file in hist_file_list: # loop through historical files
		file_start_year = int(hist_file[-20:-16])
		file_end_year = int(hist_file[-11:-7])
		if (file_end_year < start_year) or (file_start_year > end_year):
			continue
		else:
			updated_hist_file_list.append(hist_file)
	for fut_file in fut_file_list: # loop through the future files
		file_start_year = int(fut_file[-20:-16])
		file_end_year = int(fut_file[-11:-7])
		if (file_end_year < start_year) or (file_start_year > end_year):
			continue
		else:
			updated_fut_file_list.append(fut_file)
	del hist_file_list, fut_file_list

	# print(updated_hist_file_list)
	# print(updated_fut_file_list)

	# if the hist and fut updated file lists are both empty, return None
	if not updated_hist_file_list and not updated_fut_file_list: 
		return None, None, None

	# The list of files in file_list will likely not be sorted chronologically, so sort them by date and time
	# The split function takes just part of the file name string (e.g. '2512') and
	# the sorted function sorted based on numbers (so 1, 3, 2 becomes 1, 2, 3).
	sorted_hist_list = sorted(list(set(updated_hist_file_list)), key=lambda x: x.split('101-')[-1].split('.nc')[0])
	sorted_fut_list = sorted(list(set(updated_fut_file_list)), key=lambda x: x.split('101-')[-1].split('.nc')[0])
	del updated_hist_file_list, updated_fut_file_list

	# Create a new list where the sorted files are attached to their locations and combine the historical and future sorted lists
	data_list = []
	for sorted_file in (sorted_hist_list + sorted_fut_list):
		data_list.append(os.path.join(cmip6_base_dir,variable_type,model,sorted_file)) # need to include the directory location for the files
	del sorted_hist_list, sorted_fut_list
	print(data_list)
	# Open the files as xarray datasets
	dataset_list = []
	for data_loc in data_list:
		dataset_list.append(xr.open_dataset(data_loc))
	del data_list
	
	# concatenate the datasets to make one continuous dataset in time
	print("concatenating...")
	tot_dataset = xr.concat(dataset_list, dim='time')
	del dataset_list
	print("done")
	# pull the desired variable
	if variable_type == 'tasmax' or variable_type == 'tasmin': 
		var = tot_dataset[variable_type] - 273 # subtract 273 to switch from K to Celcius
	else:
		var = tot_dataset[variable_type]
	# print(var.time)
	# only take years of interest
	print("time slicing")	
	var = var.sel(time=slice(str(start_year)+'-01', str(end_year)+'-12'))
	print("done")
	print(f"var shape = {var.shape}")
	# print(var.lat)
	# print(var.lon)
	# the number of years = np.unique(var.time.dt.year).shape[0], number of months = 12, number of days = 31 (months with less fill in with nans), lat dim = var.shape[1], lon dim = var.shape[2]
	var_year_month_day = np.full([np.unique(var.time.dt.year).shape[0], 12, 31, var.shape[1], var.shape[2]], np.nan) # order is years, months, days, lat, lon
	# print(var_year_month_day.shape)
	# loop through the number of years of data
	for year_index, year in enumerate(np.unique(var.time.dt.year)):
		print(year)
		var_year = var.sel(time=str(year))
		print(var_year)
		# loop through the 12 months
		for month_index in range(1,13):
			print(month_index)
			# select only the month that month_index is on
			var_month = var_year.sel(time=var_year.time.dt.month == month_index)
			print(f"var_month shape = {var_month.shape}")
			# fill in var_year_month_day for the appropriate month and year
			var_year_month_day[year_index,month_index-1,0:var_month.shape[0],:,:] = var_month

	return var_year_month_day, var.lat.values, var.lon.values


# livneh_var has dimensions [year, month, day (31), lat, lon]
# hist_var, plus15_var, plus20_var, and plus30_var have dimensions [ensemble, year, month, day (31), lat, lon]
def calc_exceedance_days(variable_type, thresholds, percentile_list, lat, lon, var_array):
	# create an array full of nans that will hold all the information on days exceeding thresholds for the difference climate scenarios
	# order is lat, lon, threshold, percentile, year
	data_array = np.full([var_array.shape[3], var_array.shape[4], thresholds.shape[0], len(percentile_list)], np.nan) 
	# print(f"data_array shape = {data_array.shape}")

	# loop through all the CMIP6 lat/lon points over the globe
	for lon_index in range(0,lon.shape[0]): # loop through lons
#	for lon_index in range(20,21):
		# get the lon value that corresponds to lon_index
		lon_value = lon[lon_index]
		# print("Longitude loop")
		# print(datetime.datetime.now())
#		print(lon_index)
#		print(lon_value)
		for lat_index in range(0,lat.shape[0]): # loop through lats
#			print("Latitude loop")
#			print(datetime.datetime.now())
			# get the lat value that corresponds to lat_index
			lat_value = lat[lat_index]
			
			# loop through the thresholds
			for threshold_index in range(0,thresholds.shape[0]): 
				threshold = thresholds[threshold_index]	
				# print(f"threshold = {threshold}")
				# arrays to hold the number of days per year (20 years), but by month (12)
				# For example, days_per_year[:,0] would give the number of days in all 20 years of Januaries that exceed a threshold 
				days_per_year = np.zeros((var_array.shape[0], 12))
				
				# loop through months
				for month_index in range(0,12): 
					var_month = var_array[:,month_index,:,lat_index,lon_index] # order will be years, days
					# print(f"var_month shape = {var_month.shape}")
					# remove nans that were put in to days 29-31 (or 31 depending on the month) for Feb, Apr, Jun, Sep and Nov
					if month_index in [1,3,5,8,10]: # February, April, June, September, November
						var_month = var_month[:,0:np.argwhere(np.isnan(var_month))[0,:][1]]
						# print(f"var_month shape = {var_month.shape}")
						
					# calculate the number of days for the given month that exceed the threshold
					# The sum of np.sum((var_month > threshold),axis=1) is on the days dimensions
					# and the resulting shape is ensemble, years. The number of days is then stored in the days per year
					# arrays at the appropriate month index
					if variable_type == 'tasmin':
						days_per_year[:,month_index] = np.sum((var_month < threshold),axis=1)
					else:
						days_per_year[:,month_index] = np.sum((var_month > threshold),axis=1)

					del var_month
				# print(days_per_year.shape)
					
				# loop through the percentile list
				for percentile_index in range(0,len(percentile_list)):
					# print(np.percentile(np.sum(days_per_year, axis=1), percentile_list[percentile_index]))
					data_array[lat_index,lon_index,threshold_index,percentile_index] = np.percentile(np.sum(days_per_year, axis=1), percentile_list[percentile_index])
#						print("percentile loop")
#						print(datetime.datetime.now())
					# calculate the number a days that correspond to each percentile in percentile_list (eg how many days exceed the threshold at the 50th percentile)
					# then take the four day values, one for each climate scenario, and interpolate between them to have a continuous list of days through time 
					# starting at the historical and going through to the plus 3 scenario
					# days_by_year_smooth = interpolation_function(year_list, [np.percentile(np.sum(hist_days_per_year, axis=2), percentile_list[percentile_index]),\
					# 	np.percentile(np.sum(fut_var15_days_per_year, axis=2), percentile_list[percentile_index]),\
					# 	np.percentile(np.sum(fut_var20_days_per_year, axis=2), percentile_list[percentile_index]),\
					# 	np.percentile(np.sum(fut_var30_days_per_year, axis=2), percentile_list[percentile_index]),\
					# 	np.percentile(np.sum(fut_var40_days_per_year, axis=2), percentile_list[percentile_index])])
					# # fill the smooth number of days over all the years between the historical and the plus 3 scenario into the data array
					# data_array[lat_index,lon_index,threshold_index,percentile_index,:] = days_by_year_smooth
					# del days_by_year_smooth
#					print(data_array[lat_index,lon_index,threshold_index,:,:])
	print(datetime.datetime.now())
	return data_array, lat, lon # return lat and lon back just in case the lat and lon in main get overwritten to None

def interpolation_function(year_list, data_list):
	# years that correspond to the warming levels
	x = np.array(year_list) # based on the CMIP6 yml warming levels file
	x_new = np.linspace(x.min(), x.max(), int((year_list[-1]-year_list[0])+1)) # the last item is the years between the start and end year in the year_list
	year_data_array = np.full([data_list[0].shape[0], data_list[0].shape[1], data_list[0].shape[2], data_list[0].shape[3], x_new.shape[0]], np.nan)  # order is lat, lon, threshold, percentile, years

	for lat_index in range(0,data_list[0].shape[0]): # lat loop
		for lon_index in range(0,data_list[0].shape[1]): # lon loop
			for threshold_index in range(0,data_list[0].shape[2]): # threshold loop
				for percentile_index in range(0,data_list[0].shape[3]): # percentile loop
					new_data_list = []
					for array in data_list: # loop through arrays in data_list to select the element only at the current indices
						new_data_list.append(array[lat_index, lon_index, threshold_index, percentile_index])
					# create an interpolation function between the points
					f_interp = interp1d(x, new_data_list, kind='slinear')
					# create y values based on the interpolation functions
					y_smooth = f_interp(x_new)
					year_data_array[lat_index, lon_index, threshold_index, percentile_index, :] = y_smooth
					del new_data_list, f_interp, y_smooth
	return year_data_array, x_new


# function to convert an array in F to an array in C
def convert_f_to_c(fahrenheit_array):
	celcius_array = (fahrenheit_array-32)*(5/9)
	return celcius_array

# function to convert an array inches/day to an array in kg m-2 s-1
def convert_in_to_flux(inches_array):
	flux_array = (inches_array/86400)*25.4 # inches/day (1 day/ 86400 s) = inches / s * 25.4 = mm/s = kg m-2 s-1
	return flux_array

# function to convert an array in inches to an array in m
def convert_in_to_m(inches_array):
	m_array = inches_array*0.0254
	return m_array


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

	if start_year == None:
		print(f"No start year found for {model} {experiment} {warming_level}.")
		return start_year, end_year

	return start_year, end_year 

# check to see if a model, ensemble, and experiment are in the warming level dic (from the yml file).
# If the model, ensemble, and experiment are in the dic, then set in_warming_dic to True. Return in_warming_dic.
def check_in_warming_dic(model, ensemble, experiment, warming_level, warming_levels_dic):
	if warming_level == "historical":
		return True
	in_warming_dic = False
	# loop through the warming level dic for the passed warming level (e.g. warming_level_15)
	for dic in warming_levels_dic[warming_level]:
		# print(dic)
		if dic['model'] == model and dic['ensemble'] == ensemble and dic['exp'] == experiment:
			in_warming_dic = True
	return in_warming_dic


def main():
	
	variable_type = 'snd'

	experiment = 'ssp585' #ssp585 #ssp370 #ssp245

	warming_levels = ["historical", "warming_level_15", "warming_level_20", "warming_level_30", "warming_level_40"]
	# warming_level = "warming_level_15" # "warming_level_10" "warming_level_15" "warming_level_20" "warming_level_30" "warming_level_40"

	# threshold values
	if variable_type == 'tasmax':
		thresholds_in_f = np.arange(75,135,5) # max daily temps from 75-130F
		thresholds = convert_f_to_c(thresholds_in_f)
	elif variable_type == 'tasmin':
		thresholds_in_f = np.arange(-40,55,5) # min daily temps from -40-50F
		thresholds = convert_f_to_c(thresholds_in_f)
	elif variable_type == 'pr':
		thresholds_in_inches = np.arange(0.5,12.5,0.5) # rainfall of 0.5-12.0 in/day
		thresholds = convert_in_to_flux(thresholds_in_inches) # convert to kg m-2 s-1
	elif variable_type == 'snd': # snow depths in m
		thresholds_in_inches = np.arange(0.5,12.5,.5) # snow depth from 0.5-12 inches
		thresholds = convert_in_to_m(thresholds_in_inches)

	# percentiles
	percentile_list = [5, 10, 15, 20, 25, 50, 75, 80, 85, 90, 95]

	# CMIP6 base directory
	cmip6_base_dir = "/pscratch/sd/e/ebercosh/CMIP6/"

	# get a list of the subdirectories (models) for the chosen variable
	model_list = [name for name in os.listdir(os.path.join(cmip6_base_dir, variable_type)) if os.path.isdir(os.path.join(cmip6_base_dir, variable_type, name))]
	# print(model_list)

	# open up the yml file that has the start and end year dates for the different warming levels (e.g. 1 degree warmer than pre-industrial occurs between 2020-2030)
	with open("cmip6_warming_levels_all_ens_1850_1900.yml", "r") as yml_file:
		warming_levels_dic = yaml.safe_load(yml_file)

	# update model list to only include models where the model and the chosen experiment are in the warming levels yml file
	# updated_model_list = check_model_experiment_in_warming_file(model_list=model_list, experiment=experiment, warming_level=warming_level, warming_levels_dic=warming_levels_dic)
	# print(updated_model_list)

	# loop through the models in the model list
	# model_list = ['CanESM5']
	for model in model_list:
		print(model)
		if model in ["CNRM-CM6-1-HR"]:
			continue
		# get a dictionary of the file names for the model; the dictionary keys are ensemble members; the values for each ensemble 
		# member are another dictionary with keys "historical" and the experiment. The values for historical and experiment are lists
		# of the file names. If the model does not have historical AND future files, None is returned.
		file_dic = get_cmip6_files(cmip6_base_dir=cmip6_base_dir, variable_type=variable_type, model=model, experiment=experiment)
		# if None was returned (no historical and/or future files for the current model), continue on to the next model.
		if not file_dic:
			continue
		# print(file_dic)

		for ensemble in file_dic: # loop through ensembles
			# check to see if file has already been created; if it has been, continue to next iteration of ensemble loop
			if os.path.exists(f"/pscratch/sd/e/ebercosh/WELDER2/CMIP6/{variable_type}/WELDER2_global_{model}_{ensemble}_{variable_type}_exceedance_days_{experiment}.nc"):
				continue
			print(ensemble)
			warming_levels_data_list = []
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
						# calculate the midpoint of the year range, this will be the year used for the model/experiment/warming level 
						# e.g. model X for sspX is at year 20XX for 2.0 degrees warming over preindustrial levels
						mid_point_year = int((start_year+end_year)/2) 
						print(f"mid-point of start and end years = {mid_point_year}")

						var_year_month_day, lat, lon = load_cmip6_data(cmip6_base_dir=cmip6_base_dir, variable_type=variable_type, model=model, \
														hist_file_list=file_dic[ensemble]["historical"], fut_file_list=file_dic[ensemble][experiment], \
														start_year=start_year, end_year=end_year)
						
						# if var_year_month_day is None, there was a problem getting the data loaded, so continue
						if var_year_month_day is None:
							continue

						# calculate the exceedance days
						print("Calculating exceedance days...")
						data_array, lat_array, lon_array = calc_exceedance_days(variable_type=variable_type, thresholds=thresholds, percentile_list=percentile_list, \
															lat=lat, lon=lon, var_array=var_year_month_day)

						# append the mid-point of the years to the year_list, the data_array to the warming_levels_data_list, and 
						# the current warming level to the warming_levels_used_list
						year_list.append(mid_point_year)
						warming_levels_data_list.append(data_array)
						warming_levels_used_list.append(warming_level)
						del mid_point_year, data_array, warming_level
						
			if len(warming_levels_data_list) > 1: # to interpolate, we need to have data from at least two warming levels

				print(f"year list = {year_list}")


				data_array_smooth, years = interpolation_function(year_list=year_list, data_list=warming_levels_data_list)

				if variable_type == 'tasmax' or variable_type == 'tasmin':
					exceedance_days_data = xr.Dataset({variable_type + '_days': (["latitude","longitude","threshold","percentile","time"], data_array_smooth)},\
						coords={"latitude": lat_array, "longitude": lon_array, "threshold": thresholds_in_f, "percentile": percentile_list, "time": years})
					exceedance_days_data.to_netcdf(f"WELDER2_global_{model}_{ensemble}_{variable_type}_exceedance_days_{experiment}.nc")
				elif variable_type == 'pr' or variable_type == 'snd':
					exceedance_days_data = xr.Dataset({variable_type + '_days': (["latitude","longitude","threshold","percentile","time"], data_array_smooth)},\
						coords={"latitude": lat_array, "longitude": lon_array, "threshold": thresholds_in_inches, "percentile": percentile_list, "time": years})
					exceedance_days_data.to_netcdf(f"WELDER2_global_{model}_{ensemble}_{variable_type}_exceedance_days_{experiment}.nc")

				np.save(f"{model}_{ensemble}_{experiment}_warming_levels_years", np.array([warming_levels_used_list, year_list]))


if __name__ == '__main__':
	main()
