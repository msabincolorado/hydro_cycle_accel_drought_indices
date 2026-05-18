import xarray as xr
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import os
from glob import glob
import xbootstrap
from functools import partial
import multiprocessing as mp
import warnings
import xskillscore as xs
import time
import lag_time_calculation_functions as lt_funcs



if __name__ == '__main__':
    
    # Initialize ssi and spi accumulations
    ssi_accum = 30
    spi_accums = [30,90]
    for spi_accum in spi_accums:
        # Specify directories
        spi_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/drought_index_files/SPI/SPI{spi_accum}/"
        ssi_pattern = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/drought_index_files/SSI/SSI{ssi_accum}/*.nc"
        # Load the full SSI dataset once to pass to the lagged correlation function
        SSI = xr.open_mfdataset(ssi_pattern)["__xarray_dataarray_variable__"]
        # ignore warnings
        warnings.simplefilter("ignore", category=RuntimeWarning)
        # Aquire spi file names
        files = glob(spi_dir + "/*.nc")
        # Using a multiprocessing pool to calculate lag times in parallel, with maxtasksperchild=1 to prevent memory leaks from xarray datasets
        with mp.Pool(4, maxtasksperchild=1) as pool:
            func = partial(lt_funcs.lagged_correlation_wrapper_function, SSI=SSI,  ssi_accum=ssi_accum, spi_accum=spi_accum)
            pool.map(func, files)