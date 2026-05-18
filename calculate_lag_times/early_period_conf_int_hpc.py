import xarray as xr
import numpy as np
import os
from glob import glob
import xbootstrap
import warnings
import xskillscore as xs
import time
import gc
import argparse


# Purpose:  Generate 95% confidence interval around the early period response time  through bootstrapping
# Input:    spi_filename: Path to SPI netCDF file
#           ssi_accum: SSI accumulation period
#           spi_accum: SPI accumulation period
#           ssi_months: List of months to select from SSI dataset (e.g., [6, 7, 8] for summer months)
#           blocksize: Moving blocks bootstrap size
# Output:   Nothing returned, saves result of all bootstrap iterations and significance quantiles to netCDF files
# Note:     This function is currently set up to only do 500 iterations, it was run twice to get 1000 iterations
def early_period_confidence_interval(ssi_filename, ssi_accum, spi_accum, output_dir, n_iterations=1000, ssi_months=[6,7,8], blocksize=90, maxLag=300):
    warnings.simplefilter("ignore", category=RuntimeWarning)
    print("blocksize: ", blocksize)
    # Load SPI and SSI datasets, and retrieve min_lat and min_lon for file naming
    SSI = xr.open_dataset(ssi_filename, engine="netcdf4").sel(time=slice("1950", "1985"))["__xarray_dataarray_variable__"].load()
    SPI = xr.open_dataset(ssi_filename.replace("SSI_30", "SPI_30").replace("SSI30", "SPI30").replace("/SSI/","/SPI/"))["__xarray_dataarray_variable__"].load()
    min_Lat = round(np.min(SPI.latitude.data.min()),2)
    min_Lon = round(np.min(SPI.longitude.data.min()),2)
    # Align SSI and SPI datasets
    SSI, SPI = xr.align(SSI, SPI)
    SSI = SSI.sel(time=SSI.time.dt.month.isin(ssi_months))
    time_bootstrap = xbootstrap.block_bootstrap(SSI.sel(time=slice("1951","1985")).time,
                                                    blocks={"time": blocksize},
                                                    n_iteration=n_iterations,
                                                    exclude_dims=[[]],
                                                    circular=True)
    # For lagging, establish the maximum lag tested and initialize datasets to store the best lag and max correlation
    best_lag_old_OG = xr.zeros_like(SPI.sel(time="1960-01-01"))
    max_corr_old_OG = xr.zeros_like(SPI.sel(time="1960-01-01"))

    # Shift SSI by zero for computational efficiency
    SSI = SSI.shift(time=0)

    # Loop through bootstraps, and calculate lagged correlation between SPI and SSI for each bootstrap iteration
    # save the best lag and max correlation for each iteration as separate netCDF files
    start_loop_time = time.time()
    for i in range(0,200):
    # for i in range(0,20):
        # if i != 0:
        #     print(startfunc-endwrite)
        if os.path.exists(
                f"{output_dir}/{i}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_maxCorrOld_test_{min_Lat}_{min_Lon}.nc"):
            print("skipped")
            continue
        best_lag_old = best_lag_old_OG.copy()
        max_corr_old = max_corr_old_OG.copy()
        bootstrapped_time = time_bootstrap.sel(iteration=[i,i+200,i+400,i+600,i+800])
        # bootstrapped_time = time_bootstrap.sel(iteration=[i,i+20,i+40,i+60,i+80])
        iteration=i
        old_Stable = SSI.sel(time=bootstrapped_time)
        startloop = time.time()
        for shift_value in range(0, maxLag):
            spi_iteration_dates = SPI.shift(time=shift_value).sel(time=bootstrapped_time)
            lag_corr_old = xs.pearson_r(old_Stable, spi_iteration_dates, dim='time')
            max_corr_old = xr.where(max_corr_old > lag_corr_old, max_corr_old, lag_corr_old)
            best_lag_old = xr.where(max_corr_old > lag_corr_old, best_lag_old, shift_value)
            del spi_iteration_dates
        
        gc.collect()
        

        # Output best lags
        best_lag_old.to_netcdf(
            f"{output_dir}/{iteration}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_oldLag_test_{min_Lat}_{min_Lon}.nc")
        max_corr_old.to_netcdf(
            f"{output_dir}/{iteration}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_maxCorrOld_test_{min_Lat}_{min_Lon}.nc")
        endwrite= time.time()

        print(f"Iteration {i} done, total time: {endwrite-start_loop_time} seconds")
    del (SSI, SPI)
    gc.collect()


if __name__ == '__main__':
    warnings.simplefilter("ignore", category=RuntimeWarning)

    # Parse command line arguments containing the file name
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="Path to input SPI file")
    args = parser.parse_args()

    # Parameters for the analysis
    spi_accum=30
    ssi_accum=30
    n_iterations = 1000
    months = [6,7,8]
    blocksize=90
    maxLag=300

    # Output directory
    output_dir = f"/scratch/alpine/masa6503/output/drought_indices_hydro_accel/early_period_conf_int/block_size90_full1000" # change to your desired output directory
    # output_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/testing" # change to your desired output directory

    os.makedirs(output_dir, exist_ok=True)
    
    # Process the single file passed in by SLURM
    early_period_confidence_interval(
        args.file,
        ssi_accum=ssi_accum,
        spi_accum=spi_accum,
        output_dir=output_dir,
        blocksize=blocksize,
        maxLag=maxLag
    )