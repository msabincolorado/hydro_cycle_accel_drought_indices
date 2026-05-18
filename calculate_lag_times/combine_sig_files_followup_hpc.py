
import xarray as xr
import numpy as np
import os
from glob import glob
import argparse

def combine_all(input_dir, input_filename, output_dir, output_path):
    print("started combining all")
    file=xr.open_mfdataset(f"{input_dir}/*{input_filename}.nc", combine='nested', concat_dim='iteration')
    print("opened all files")
    file.to_netcdf(f"{output_dir}/{output_path}.nc", mode='w', format='NETCDF4')
    print(f"Saved {output_path}.nc to {output_dir}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_directory", required=True, help="Path to SPI files")
    args = parser.parse_args()
    input_dir = args.input_directory
    parent_dir = os.path.dirname(input_dir)
    base_dir = os.path.basename(parent_dir)

    spi_accum=30
    ssi_accum=30

    final_input_dir = f"{parent_dir}/combined_iterations/spatial_combining_{base_dir}"
    final_input_path = f"_SPI_{spi_accum}_SSI_{ssi_accum}_lag"
    final_output_dir = f"{parent_dir}/combined_iterations/final_iteration_combining_{base_dir}"
    print(f"Final input directory: {final_input_dir}")
    print(f"Final input path: {final_input_path}")
    print(f"Final output directory: {final_output_dir}")
    os.makedirs(final_output_dir, exist_ok=True)
    final_output_path = f"SPI_{spi_accum}_SSI_{ssi_accum}_1000_iteration_sig"

    combine_all(final_input_dir, final_input_path, final_output_dir, final_output_path)
