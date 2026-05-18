import xarray as xr
import numpy as np
import os
from glob import glob
import argparse

def combine_iterations_first(iter, input_dir, input_filename, output_dir, output_path):
    print(f"{input_dir}/{iter}{input_filename}*.nc")
    if os.path.exists(f"{output_dir}/{iter}{output_path}.nc"):
        print(f"File {output_dir}/{iter}{output_path}.nc already exists. Skipping iteration {iter}.")
        return
    file=xr.open_mfdataset(f"{input_dir}/{iter}{input_filename}*.nc")
    file.to_netcdf(f"{output_dir}/{iter}{output_path}.nc", mode='w', format='NETCDF4')

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--task_id", required=True, help="Task ID for the current iteration")
    parser.add_argument("--input_directory", required=True, help="Path to SPI files")
    args = parser.parse_args()
    iteration = int(args.task_id)
    input_dir = args.input_directory

    parent_dir = os.path.dirname(input_dir)
    base_dir = os.path.basename(parent_dir)

    spi_accum=30
    ssi_accum=30
    # input_dir = f"/scratch/alpine/masa6503/output/drought_indices_hydro_accel/early_period_conf_int/block_size90_full1000"
    # print("here")
    input_path = f"_SPI_{spi_accum}_SSI_{ssi_accum}_oldLag_test_"
    output_dir = f"{parent_dir}/combined_iterations/spatial_combining_{base_dir}"
    # print("here2")
    os.makedirs(output_dir, exist_ok=True)
    # print("here3")
    output_path = f"_SPI_{spi_accum}_SSI_{ssi_accum}_lag"

    combine_iterations_first(iter=iteration, input_dir=input_dir, input_filename=input_path, output_dir=output_dir, output_path=output_path) 
