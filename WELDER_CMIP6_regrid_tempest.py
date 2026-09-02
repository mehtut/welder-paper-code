import os
import numpy as np
import xarray as xr
import subprocess as sp

def list_of_all_file_paths(directory_path):

	files_in_directory = []
	for item_name in os.listdir(directory_path):
		item_path = os.path.join(directory_path, item_name)
		# make sure item is a file and that it ends with .nc
		if os.path.isfile(item_path) and item_name.endswith(".nc") and "remapped" not in item_name:
			files_in_directory.append(item_path)

	return files_in_directory

def main():

	directory_path = "/pscratch/sd/e/ebercosh/WELDER2/CMIP6/windspeed/ssp245"
	variable_name = "windspeed_days" #"tasmax_days" "tasmin_days" "cooling_degree_days" "heating_degree_days" "freeze_thaw_cycles" "snd_days" "windspeed_days" "pr_days"
	
	file_path_list = list_of_all_file_paths(directory_path=directory_path)
	# print(file_path_list)

	for file_path in file_path_list:
		print(file_path)
		input_file_path = f"{directory_path}/{file_path.split('/')[-1][:-3]}_reorder.nc"
		output_file_path = f"{directory_path}/{file_path.split('/')[-1][:-3]}_remapped.nc"
		if os.path.exists(output_file_path): # check to see if file was already remapped 
			continue
		# print(file_path.split('/')[-1][:-3])
		# print(f"{file_path.split('/')[-1][:-3]}_reorder.nc")

		original_data = xr.open_dataset(file_path) # order is lat, lon, threshold, percentile, time
		print(original_data[variable_name].shape)
		# lat and lon need to be in the right most positions for regridding
		var_temp1 = np.moveaxis(original_data[variable_name].values, 0, -1) # move lat to the end, so order is lon, threshold, percentile, time, lat
		var_temp2 = np.moveaxis(var_temp1, 0, -1) # move lon to the end, so order is threshold, percentile, time, lat, lon
		print(var_temp2.shape)

		temp_data = xr.Dataset({variable_name: (["threshold","percentile","time","latitude","longitude"], var_temp2)},\
							coords={"threshold": original_data.threshold, "percentile": original_data.percentile, \
							"time": original_data.time, "latitude": original_data.latitude, "longitude": original_data.longitude})

		temp_data.to_netcdf(f"{directory_path}/{file_path.split('/')[-1][:-3]}_reorder.nc")

		# use TempestRemap to regrid original data that has been reordered
		# generate a mesh for the target grid, lat dim 192, lon dim 288
		cmd = f"GenerateRLLMesh --lon 288 --lat 192 --file mesh_new.g"
		sp.check_call(cmd.split())
		# generate a mesh for original data
		cmd = f"GenerateRLLMesh --lon {original_data[variable_name].shape[1]} --lat {original_data[variable_name].shape[0]} --file mesh_old.g"
		sp.check_call(cmd.split())
		# generate the overlap mesh between the old and the new grids
		cmd = "GenerateOverlapMesh --a mesh_old.g --b mesh_new.g --out overlap_mesh.g"
		sp.check_call(cmd.split())
		# generate the map file from the old grid to the new grid
		cmd = "GenerateOfflineMap --in_mesh mesh_old.g --out_mesh mesh_new.g --ov_mesh overlap_mesh.g --in_np 1 --out_map map.nc"
		sp.check_call(cmd.split())
		# remap the data and write out the new file
		cmd = f"ApplyOfflineMap --map map.nc --var {variable_name} --in_data {input_file_path} --out_data {output_file_path}"
		sp.check_call(cmd.split())
		# delete temporary reordered file
		os.remove(input_file_path)

		del original_data, var_temp1, var_temp2, temp_data

if __name__ == '__main__':
	main()


# target_data = xr.open_dataset("WELDER2_global_NorESM2-MM_r1i1p1f1_tasmax_exceedance_days_ssp585.nc")

# original_data = xr.open_dataset("WELDER2_global_MIROC-ES2L_r1i1p1f2_tasmax_exceedance_days_ssp585.nc")

# temp1 = np.moveaxis(original_data.tasmax_days.values, 0, -1)
# temp2 = np.moveaxis(temp1, 0, -1)
# temp2.shape

# temp_data = xr.Dataset({'tasmax_days': (["threshold","percentile","time","latitude","longitude"], temp2)},\
# 					coords={"threshold": original_data.threshold, "percentile": original_data.percentile, \
# 					"time": original_data.time, "latitude": original_data.latitude, "longitude": original_data.longitude})

# temp_data.to_netcdf(f"WELDER2_global_MIROC-ES2L_r1i1p1f2_tasmax_exceedance_days_ssp585_regrid.nc")


# cmd = f"GenerateRLLMesh --lon 288 --lat 192 --file mesh_new.g"

# sp.check_call(cmd.split())

# cmd = f"GenerateRLLMesh --lon 128 --lat 64 --file mesh_old.g"

# sp.check_call(cmd.split())

# cmd = "GenerateOverlapMesh --a mesh_old.g --b mesh_new.g --out overlap_mesh.g"

# sp.check_call(cmd.split())

# cmd = "GenerateOfflineMap --in_mesh mesh_old.g --out_mesh mesh_new.g --ov_mesh overlap_mesh.g --in_np 1 --out_map map.nc"

# sp.check_call(cmd.split())

# cmd = "ApplyOfflineMap --map map.nc --var tasmax_days --in_data WELDER2_global_MIROC-ES2L_r1i1p1f2_tasmax_exceedance_days_ssp585_regrid.nc --out_data WELDER2_global_MIROC-ES2L_r1i1p1f2_tasmax_exceedance_days_ssp585_remapped.nc"

# sp.check_call(cmd.split())

