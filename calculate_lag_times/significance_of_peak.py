import xarray as xr
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import os
from glob import glob
import xbootstrap
from functools import partial
import multiprocessing as mp
import warnings
import lag_time_calculation_functions as lt_funcs



if __name__ == '__main__':

    # Specify accumulation periods and months to analyze
    spi_accums = [30,90]
    ssi_accum=30
    ssi_months = [6,7,8]

    # Specify block size for block bootstrap, and number of iterations
    block_size = 90
    n_iterations = 1000
    
    # Loop through spi accumulations
    for spi_accum in spi_accums:
        # Make output directories
        output_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/lagged_correlations/peak_significance/SPI_{spi_accum}_SSI_{ssi_accum}/1951_2020"
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir+"/intermediate_files", exist_ok=True)

        # Specify where SPI files are located
        spi_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/drought_index_files/SPI/SPI{spi_accum}/"

        # Load in SSI
        ssi_pattern = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/drought_index_files/SSI/SSI{ssi_accum}/*.nc"
        full_SSI = xr.open_mfdataset(ssi_pattern).sel(time=slice("1951", "2020"))["__xarray_dataarray_variable__"]

        # Create a block bootstrap for time dimension of SSI
        time_bootstrap = xbootstrap.block_bootstrap(full_SSI.sel(time=full_SSI.time.dt.month.isin(ssi_months)).time,
                                                    blocks={"time": block_size},
                                                    n_iteration=n_iterations,
                                                    exclude_dims=[[]],
                                                    circular=True)
        # Ignore runtime warnings
        warnings.simplefilter("ignore", category=RuntimeWarning)

        # Collect spi filenames
        files = glob(spi_dir + "/*.nc")
        
        # Using multiprocessing, apply the zero_lag_confidence_interval function to generate confidence intervals of zero-lag correlations
        with mp.Pool(6) as pool:
            func = partial(lt_funcs.zero_lag_confidence_interval, ssi=full_SSI, 
                           time_bootstrap=time_bootstrap, months=ssi_months, 
                           output_dir=output_dir)
            pool.map(func, files)