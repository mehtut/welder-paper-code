import os
import numpy as np
import xarray as xr
import xesmf as xe
from scipy.interpolate import interp1d


def get_model_list(variable_type, experiment):
	'''Function that returns a list of unique CMIP6 models

	Keyword arguments:
	variable_type -- (string) the CMIP6 variable (e.g. tasmax) 
	experiment -- (string) the CMIP6 experiment (e.g. ssp585)
	'''	
	base_dir = "/pscratch/sd/e/ebercosh/WELDER2/CMIP6/"
	file_prefix_list = []
	# loop through the files in the directory and save the model names only
	for root, dirs, files in os.walk(os.path.join(base_dir, variable_type, experiment)): 
		for file in files:
			if file.endswith(".nc"):
				if "ensemble" in file:
					file_prefix_list.append(file.split("_ensemble")[0].split("global_")[-1]) 
				else:
					# split off beginning and end of file name to retain only the model name
					file_prefix_list.append(file.split("_r")[0].split("global_")[-1]) 
	# return the list of unique models
	return list(set(file_prefix_list))
	

def file_path_for_model(variable_type, experiment, model):

	base_dir = "/pscratch/sd/e/ebercosh/WELDER2/CMIP6/"

	# loop through the files in the directory and save the model names only
	for item_name in os.listdir(os.path.join(base_dir, variable_type, experiment)):
		item_path = os.path.join(base_dir, variable_type, experiment, item_name)
		# make sure item is a file and that it ends with .nc
		if os.path.isfile(item_path) and item_name.endswith("remapped.nc") and model in item_name:
			if "ensemble_average" in item_name: # for ensemble averages
				file_path = f"{base_dir}{variable_type}/{experiment}/{item_name}"
				return file_path
			file_path = f"{base_dir}{variable_type}/{experiment}/{item_name}"

	return file_path


# def determine_dimensions(file_path_list):

# 	time_shape = 0
# 	time = None
# 	# loop through all of the models to determine which one has the longest time
# 	for file in file_path_list:
# 		# print(file)
# 		data = xr.open_dataset(file)
# 		print(data.time.shape[0])
# 		if data.time.shape[0] >= time_shape:
# 			time_shape = data.time.shape[0]
# 			time = data.time.values

# 	return time, time_shape, data.lat.shape[0], data.lon.shape[0], data.threshold.shape[0], data.percentile.shape[0]

def determine_dimensions(file_path_list):

	time_shape = 100
	time = None
	# loop through all of the models to determine which one has the longest time
	for file in file_path_list:
		print(file)
		data = xr.open_dataset(file)
		print(data.time.shape[0])
		if data.time.shape[0] <= time_shape:
			time_shape = data.time.shape[0]
			time = data.time.values

	return time, time_shape, data.lat.shape[0], data.lon.shape[0], data.threshold.shape[0], data.percentile.shape[0]


def multi_model_average(file_path_list, variable_type):
	# print(f"{file_path_list[0].split('/WELDER2_')[0]}/WELDER2_global_multi_model_average_{variable_type}_{file_path_list[0].split(f'_{variable_type}_')[-1]}")
	if os.path.exists(f"{file_path_list[0].split('/WELDER2_')[0]}/WELDER2_global_multi_model_average_{variable_type}_{file_path_list[0].split(f'_{variable_type}_')[-1]}"):
		return None

	variable_name_dic = {"tasmax" : "tasmax_days", "tasmin" : "tasmin_days", "cooling_degree_days" : "cooling_degree_days", "heating_degree_days" : "heating_degree_days", \
						"freeze_thaw_cycles" : "freeze_thaw_cycles", "snd" : "snd_days", "windspeed" : "windspeed_days", "pr" : "pr_days", "mold" : "mold_index_ratio"}

	time, time_shape, lat_shape, lon_shape, threshold_shape, percentile_shape = determine_dimensions(file_path_list=file_path_list)
	print(time_shape)
	print(time)
	
	multi_model_avg = np.full((threshold_shape, percentile_shape, time_shape, lat_shape, lon_shape), np.nan)
	print(multi_model_avg.shape)

	for threshold_index in range(0,threshold_shape):
		for percentile_index in range(0,percentile_shape):
			# create empty array to hold all ensemble data, order is ensemble, time, lat, lon
			model_array = np.full((len(file_path_list), time_shape, lat_shape, lon_shape), np.nan)

			for model_index, file_path in enumerate(file_path_list): # loop through models
				print(file_path)
				data = xr.open_dataset(file_path)
				
				# get the index of the first year of the current model in the time array from the finest_model_dic
				# first_index = np.where(time == data.time[0].values)[0][0]
				# last_index = np.where(time == data.time[-1].values)[0][0]
				first_index = np.where(data.time.values == time[0])[0][0]
				print(first_index)
				last_index = np.where(data.time.values == time[-1])[0][0]
				print(last_index)

				# model_array[model_index,first_index:last_index+1,:,:] = data[variable_name_dic[variable_type]][threshold_index,percentile_index,:,:,:].values
				model_array[model_index,:,:,:] = data[variable_name_dic[variable_type]][threshold_index,percentile_index,first_index:last_index+1,:,:].values

			masked_model_array = np.ma.masked_invalid(model_array)
			# print(masked_ensemble_array.shape)
			multi_model_avg[threshold_index,percentile_index,:,:,:] = np.ma.mean(masked_model_array, axis=0)
	

	# # mask nans
	# print("masking...")
	# masked_ensemble_array = np.ma.masked_invalid(ensemble_array)
	# # average all of the ensembles
	# print("averaging...")
	# ensemble_avg = np.ma.mean(masked_ensemble_array, axis=0)
	# print(ensemble_avg.shape)

	multi_model_avg_data = xr.Dataset({variable_name_dic[variable_type]: (["threshold","percentile","time","lat","lon"], multi_model_avg)},\
					coords={"threshold": data.threshold.values, "percentile": data.percentile.values, \
					"time": time, "lat": data.lat.values, "lon": data.lon.values})
	multi_model_avg_data.to_netcdf(f"{file_path.split('/WELDER2_')[0]}/WELDER2_global_multi_model_average_{variable_type}_{file_path.split(f'_{variable_type}_')[-1]}")
	
	
	return None


def main():

	variable_type = 'windspeed' #'freeze_thaw_cycles' 'mold' 'tasmax' 'windspeed' 'tasmin' 'cooling_degree_days' 'heating_degree_days' 'freeze_thaw_cycles' 'snd' 'windspeed' 'pr' 'mold'

	experiment = 'ssp245' #ssp585 #ssp370 #ssp245

	model_list = get_model_list(variable_type=variable_type, experiment=experiment)
	print(model_list)

	file_path_list = []

	# loop through the models
	for model in model_list:
		print(model)
		# get the paths of all files for the current model
		file_path = file_path_for_model(variable_type=variable_type, experiment=experiment, model=model)
		file_path_list.append(file_path)
		del file_path

	print(file_path_list)
	print(len(model_list))
	print(len(file_path_list))
	
	multi_model_average(file_path_list=file_path_list, variable_type=variable_type)


if __name__ == '__main__':
	main()