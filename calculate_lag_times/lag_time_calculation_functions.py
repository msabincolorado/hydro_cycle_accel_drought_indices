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
import gc
import pandas as pd

# Purpose:  For lat/lon/time matching files of SSI and SPI (xarray), calculate the lagged correlation at every grid cell
# Input:    SSI: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           SPI: xarray dataset of precipitation index (SPI) with dimensions (time, lat, lon)
#           spi_accum: Accumulation period for SPI (e.g., 30, 90)
#           ssi_accum: Accumulation period for SSI (e.g., 30, 90)
#           min_lat, min_lon: Minimum latitude and longitude for the grid cell being processed (used for output file naming)
#           max_lag: Maximum lag to consider for correlation calculation
#           best_lag_early_period: xarray dataset to store the best lag for the early period (1951-1985) at every grid cell
#           max_corr_early_period: xarray dataset to store the maximum correlation for the early period (1951-1985) at every grid cell
#           best_lag_late_period: xarray dataset to store the best lag for the late period (1986-2020) at every grid cell
#           max_corr_late_period: xarray dataset to store the maximum correlation for the late period (1986-2020) at every grid cell
#           output_dir: Directory to save the output netCDF files for best lag and maximum correlation for both periods
#           early_period_start_year, late_period_start_year, early_period_end_year, late_period_end_year: Start and end years for the early and late periods (default values provided)
# Output:   Nothing returned, saves netcdf file of optimal lag and maximum correlation for early period, late period, and full period for each grid cell
def lagged_correlation_function(SSI, SPI, spi_accum, ssi_accum, min_lat, min_lon, 
                                max_lag, best_lag_early_period, max_corr_early_period, 
                                best_lag_late_period, max_corr_late_period, output_dir, 
                                early_period_start_year="1951", late_period_start_year="1986", 
                                early_period_end_year= "1985", late_period_end_year="2020"):
    
    # These are to store the results of the full time period
    max_corr=max_corr_early_period.copy()
    best_lag=best_lag_late_period.copy()

    # Subset the SSI and SPI datasets for the early and late periods
    # The .shift(time=0) does not change results, but for some reason makes code run much faster
    early_period_SSI = SSI.sel(time=slice(early_period_start_year, early_period_end_year)).shift(time=0)
    late_period_SSI = SSI.sel(time=slice(late_period_start_year, late_period_end_year)).shift(time=0)
    SSI = SSI.sel(time=slice(early_period_start_year, late_period_end_year)).shift(time=0)


    # Loop through each lag value
    for shift_value in range(0, max_lag):
        # Calculate the lagged correlation for the early period, update best lag if this lag has a higher correlation than the previous best lag
        lagged_correlation_early_period = xs.pearson_r(early_period_SSI, SPI.shift(time=shift_value).sel(time=early_period_SSI.time), dim='time')
        max_corr_early_period = xr.where(max_corr_early_period > lagged_correlation_early_period, max_corr_early_period, lagged_correlation_early_period)
        best_lag_early_period = xr.where(max_corr_early_period > lagged_correlation_early_period, best_lag_early_period, shift_value)

        # Calculate the lagged correlation for the late period, update best lag if this lag has a higher correlation than the previous best lag
        lagged_correlation_late_period = xs.pearson_r(late_period_SSI, SPI.shift(time=shift_value).sel(time=late_period_SSI.time), dim='time')
        max_corr_late_period = xr.where(max_corr_late_period > lagged_correlation_late_period, max_corr_late_period, lagged_correlation_late_period)
        best_lag_late_period = xr.where(max_corr_late_period > lagged_correlation_late_period, best_lag_late_period, shift_value)

        # Calculate the lagged correlation for the full period, update best lag if this lag has a higher correlation than the previous best lag
        lag_corr = xs.pearson_r(SSI, SPI.shift(time=shift_value).sel(time=SSI.time), dim='time')
        max_corr = xr.where(max_corr > lag_corr, max_corr, lag_corr)
        best_lag = xr.where(max_corr > lag_corr, best_lag, shift_value)

    # After loop is finished, save all results to netCDF files
    best_lag_early_period.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_early_period_lag_{min_lat}_{min_lon}.nc")
    max_corr_early_period.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_early_period_max_corr_{min_lat}_{min_lon}.nc")

    best_lag_late_period.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_late_period_lag_{min_lat}_{min_lon}.nc")
    max_corr_late_period.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_late_period_max_corr_{min_lat}_{min_lon}.nc")
    
    best_lag.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_full_period_lag_{min_lat}_{min_lon}.nc")
    max_corr.to_netcdf(
        f"{output_dir}/SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_full_period_max_corr_{min_lat}_{min_lon}.nc")
    

# Purpose:  Wrapper function for lagged_correlation_function to allow it to be used in multiprocessing framework
# Input:    SPI filename: Path to SPI netCDF file 
#           SSI: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           spi_accum: Accumulation period for SPI (e.g., 30, 90)
#           ssi_accum: Accumulation period for SSI (e.g., 30, 90)
# Output:   Nothing returned, lagged_correlation_function saves netcdf file of optimal lag and maximum correlation for early period, late period, and full period for each grid cell
def lagged_correlation_wrapper_function(SPI_filename, SSI, ssi_accum, spi_accum):
    # Ignore runtime warnings
    warnings.simplefilter("ignore", category=RuntimeWarning)

    # Open SPI file, and retrieve min_lat and min_lon for file naming
    SPI = xr.open_dataset(SPI_filename, engine="netcdf4")["__xarray_dataarray_variable__"].clip(-3.1,3.1)
    min_lat = np.round(np.min(SPI.latitude.data.min()),2)
    min_lon = np.round(np.min(SPI.longitude.data.min()),2)

    # Align SSI and SPI datasets to ensure they are ordered exactly the same
    SSI, SPI = xr.align(SSI, SPI)

    # Select only summer months from SSI
    SSI = SSI.sel(time=SSI.time.dt.month.isin([6, 7, 8]))
    # Clip SSI to -3.1 to 3.1 to prevent extreme outliers
    SSI = SSI.load().clip(-3.1,3.1)

    # Create template for lag and max correlation datasets to be filled in by lagged_correlation_function, and saved as netCDF files
    lag_zeros = xr.zeros_like(SPI.sel(time="1960-01-01"))
    max_corr_zeros = xr.zeros_like(SPI.sel(time="1960-01-01"))

    # Establish output directory and make output directories if needed
    output_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/lagged_correlations/response_times/SPI_{spi_accum}_SSI_{ssi_accum}/"
    os.makedirs(output_dir, exist_ok=True)
    lagged_correlation_function(SSI=SSI, SPI=SPI, spi_accum=spi_accum, ssi_accum=ssi_accum,
                                min_lat=min_lat, min_lon=min_lon, max_lag=300, best_lag_early_period=lag_zeros,
                                max_corr_early_period=max_corr_zeros,  best_lag_late_period = lag_zeros, 
                                max_corr_late_period = max_corr_zeros, output_dir=output_dir)
    


# Purpose:  Generate 95% confidence interval around the full period zero-lag correlation through bootstrapping
# Input:    spi_filename: Path to SPI netCDF file
#           ssi: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           time_bootstrap: xarray dataset generated by xbootstrap.block_bootstrap function, containing the time indices for each bootstrap iteration
#           months: List of months to select from SSI dataset (e.g., [6, 7, 8] for summer months)
#           output_dir: Directory to save the output netCDF files for the confidence intervals for each grid cell
# Output:   Nothing returned, saves result of all bootstrap iterations and significance quantiles to netCDF files
def zero_lag_confidence_interval(spi_filename, ssi, time_bootstrap, months, output_dir):

    # Open SPI file and select time range, and retrieve min_lat and min_lon for file naming
    spi=xr.open_dataset(spi_filename, engine="netcdf4").sel(time=slice("1950", "2020"))["__xarray_dataarray_variable__"]
    min_lat = np.round(np.min(spi.latitude.data.min()),2)
    min_lon = np.round(np.min(spi.longitude.data.min()),2)

    # Align SPI and SSI, and select relevant months for SSI
    ssi, spi = xr.align(ssi, spi)
    ssi = ssi.sel(time=ssi.time.dt.month.isin(months))
    ssi = ssi.load()

    # Check if this spi file has already been processed, if so skip
    if os.path.exists(f"{output_dir}/lat_lon_{min_lat}_{min_lon}_quantiles.nc"):
        print("skipped")
        return
    
    # Loop through bootstraps, and calculate correlation between spi and ssi for each bootstrap iteration
    # Each iteration saved as separate netcdf
    for i in np.array(time_bootstrap.iteration):
        corr = xr.corr(spi.shift(time=0).sel(time=time_bootstrap.sel(iteration=i)),
                       ssi.shift(time=0).sel(time=time_bootstrap.sel(iteration=i)), dim="time")
        corr.to_netcdf(
            f"{output_dir}/intermediate_files/lat_lon_{min_lat}_{min_lon}_iteration_{i}.nc")

    # Ensure datasets are deleted once they are not needed any more
    del(spi, ssi, time_bootstrap)

    # Open all the iterations, and calculate quantiles for significance thresholds, and save to netCDF file
    all_iterations = xr.open_mfdataset(
        f"{output_dir}/intermediate_files/lat_lon_{min_lat}_{min_lon}_iteration_*.nc",
        combine="nested", concat_dim="iteration").load()
    quantiles = all_iterations.quantile([0.025, 0.95, 0.975, 0.99], dim="iteration")
    quantiles.to_netcdf(f"{output_dir}/lat_lon_{min_lat}_{min_lon}_quantiles.nc")


# Purpose:  Generate 95% confidence interval around the early period response time  through bootstrapping
# Input:    spi_filename: Path to SPI netCDF file
#           ssi_accum: SSI accumulation period
#           spi_accum: SPI accumulation period
#           ssi_months: List of months to select from SSI dataset (e.g., [6, 7, 8] for summer months)
#           blocksize: Moving blocks bootstrap size
# Output:   Nothing returned, saves result of all bootstrap iterations and significance quantiles to netCDF files
# Note:     This function is currently set up to only do 500 iterations, it was run twice to get 1000 iterations
def early_period_confidence_interval(spi_filename, ssi_accum, spi_accum, output_dir, ssi_months=[6,7,8], blocksize=90):
    warnings.simplefilter("ignore", category=RuntimeWarning)
    # Load SPI and SSI datasets, and retrieve min_lat and min_lon for file naming
    SPI = xr.open_dataset(spi_filename, engine="netcdf4").sel(time=slice("1950", "1985"))["__xarray_dataarray_variable__"].load()
    SSI = xr.open_dataset(spi_filename.replace("SPI_30", "SSI_30").replace("SPI30", "SSI30").replace("/SPI/","/SSI/"))["__xarray_dataarray_variable__"].load()
    min_Lat = round(np.min(SPI.latitude.data.min()),2)
    min_Lon = round(np.min(SPI.longitude.data.min()),2)
    # Align SSI and SPI datasets
    SSI, SPI = xr.align(SSI, SPI)
    SSI = SSI.sel(time=SSI.time.dt.month.isin(ssi_months))
    time_bootstrap = xbootstrap.block_bootstrap(SSI.sel(time=slice("1951","1985")).time,
                                                    blocks={"time": blocksize},
                                                    n_iteration=500,
                                                    exclude_dims=[[]],
                                                    circular=True)
    # For lagging, establish the maximum lag tested and initialize datasets to store the best lag and max correlation
    maxLag=300
    best_lag_old_OG = xr.zeros_like(SPI.sel(time="1960-01-01"))
    max_corr_old_OG = xr.zeros_like(SPI.sel(time="1960-01-01"))

    # Shift SSI by zero for computational efficiency
    SSI = SSI.shift(time=0)

    # Loop through bootstraps, and calculate lagged correlation between SPI and SSI for each bootstrap iteration
    # save the best lag and max correlation for each iteration as separate netCDF files
    # for i in range(0,100):
    for i in range(0,20):
        endwrite=time.time()
        startfunc = time.time()
        if i != 0:
            print(startfunc-endwrite)
        if os.path.exists(
                f"{output_dir}/{i}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_maxCorrOld_test_{min_Lat}_{min_Lon}.nc"):
            print("skipped")
            continue
        best_lag_old = best_lag_old_OG.copy()
        max_corr_old = max_corr_old_OG.copy()
        # bootstrapped_time = time_bootstrap.sel(iteration=[i,i+100,i+200,i+300,i+400])
        bootstrapped_time = time_bootstrap.sel(iteration=[i,i+20,i+40,i+60,i+80])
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
        
        endloop = time.time()

        # Output best lags
        best_lag_old.to_netcdf(
            f"{output_dir}/{iteration}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_oldLag_test_{min_Lat}_{min_Lon}.nc")
        max_corr_old.to_netcdf(
            f"{output_dir}/{iteration}_SPI_{str(spi_accum)}_SSI_{str(ssi_accum)}_maxCorrOld_test_{min_Lat}_{min_Lon}.nc")
        endwrite= time.time()
    del (SSI, SPI)
    gc.collect()


# Purpose:  Run a single lagged correlation (used for the regional analysis)
# Input:    SSI: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           SPI: xarray dataset of precipitation index (SPI) with dimensions (time, lat, lon)
#           spi_accum: Accumulation period for SPI (e.g., 30, 90)
#           ssi_accum: Accumulation period for SSI (e.g., 30, 90)
#           region_name: Minimum latitude and longitude for the grid cell being processed (used for output file naming)
#           max_lag: Maximum lag to consider for correlation calculation
#           best_lag: xarray dataset to store the best lag
#           max_corr: xarray dataset to store the maximum correlation
#           output_dir: Directory to save the output netCDF files for best lag and maximum correlation
#           start_year, end_year: Start and end years 
# Output:   Nothing returned, saves netcdf file of optimal lag and maximum correlation for early period, late period, and full period for each grid cell
def lagged_correlation_function(ssi, spi, spi_accum, ssi_accum, region_name, 
                                max_lag, best_lag, max_corr, output_dir, 
                                start_year="1951", end_year="1986", months=[6,7,8]):
    
    # Subset the SSI and SPI datasets for the start and end years
    ssi = ssi.sel(time=ssi.time.dt.month.isin(months)).sel(time=slice(start_year, end_year)).shift(time=0)

    # Data structure to store all lagged correlations values for later plotting
    lag_accum_full = np.zeros(max_lag)

    # Loop through each lag value
    for shift_value in range(0, max_lag):
        # Calculate the lagged correlation for the full period, update best lag if this lag has a higher correlation than the previous best lag
        lag_corr = xs.pearson_r(ssi, spi.shift(time=shift_value).sel(time=ssi.time), dim='time')
        max_corr = xr.where(max_corr > lag_corr, max_corr, lag_corr)
        best_lag = xr.where(max_corr > lag_corr, best_lag, shift_value)
        lag_accum_full[shift_value] = lag_corr.data

    best_lag.to_netcdf(
        f"{output_dir}/{region_name}_spi_{str(spi_accum)}_ssi_{str(ssi_accum)}_lag_{start_year}_{end_year}.nc")
    max_corr.to_netcdf(
        f"{output_dir}/{region_name}_spi_{str(spi_accum)}_ssi_{str(ssi_accum)}_max_corr_{start_year}_{end_year}.nc")
    
    lag_accum_full_df = pd.DataFrame(index=[spi_accum], columns=range(max_lag))
    lag_accum_full_df.loc[spi_accum] = lag_accum_full

    lag_accum_full_df.to_csv(
        f"{output_dir}/{region_name}_spi_{str(spi_accum)}_ssi_{str(ssi_accum)}_lag_accum_{start_year}_{end_year}.csv")