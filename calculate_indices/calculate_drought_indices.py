import multiprocessing as mp
import xarray as xr
import numpy as np
from xarray import open_dataset
import os
import math
import drought_index_calculation_functions as index_scoring
from functools import partial

data_dir = "/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data"

if __name__ == '__main__':
    # Aquire soil moisture files
    ssi_input_dir = f"{data_dir}/ERA5_Land_soil_moisture/"
    sm_files = os.listdir(ssi_input_dir)
    ssi_accum=30
    # Using a multiprocessing pool to calculate SSI in parallel, with maxtasksperchild=1 to prevent memory leaks from xarray datasets
    with mp.Pool(6,maxtasksperchild=1) as pool:
        output_dir = f"{data_dir}/drought_index_files/SSI/SSI{ssi_accum}/"
        process_chunk_SM_partial = partial(index_scoring.file_to_drought_index, output_dir=output_dir, 
                                           input_dir=ssi_input_dir, index_type="SSI", accum_period=ssi_accum)
        pool.map(process_chunk_SM_partial, sm_files)

    spi_input_dir = f"{data_dir}/ERA5_Land_precip/"
    precip_files = os.listdir(spi_input_dir)
    for spi_accum in [30,90]:
        output_dir = f"{data_dir}/drought_index_files/SPI/SPI{spi_accum}/"
        process_chunk_TP_partial = partial(index_scoring.file_to_drought_index, output_dir=output_dir, 
                                           input_dir=spi_input_dir, index_type="SPI", accum_period=spi_accum)
        with mp.Pool(6,maxtasksperchild=1) as pool:
            pool.map(process_chunk_TP_partial, precip_files)
   



