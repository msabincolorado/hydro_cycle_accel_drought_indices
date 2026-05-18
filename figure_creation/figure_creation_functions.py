import xarray as xr
import numpy as np
import os
import pandas as pd
import cartopy
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature
import seaborn as sns
import xskillscore as xs
import matplotlib.patches as patches
import time
import xbootstrap as xb

# Purpose:  Calculate lagged correlations for figure 1
# Input:    SSI: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           SPI: xarray dataset of precipitation index (SPI) with dimensions (time, lat, lon)
#           max_lag: integer, maximum lag to calculate correlations for (e.g. 90 for 90 day lag)
#           start_year: integer, starting year for analysis (e.g. 1951) -- must be string
#           end_year: integer, ending year for analysis (e.g. 2020) -- must be string
#           months: list of integers, months to include in analysis (e.g. [6,7,8] for June-August)
# Output:   Returns an array containing correlations at every lag. Index corresponds to lag
def figure1_lagging(SSI, SPI, max_lag, start_year, end_year, months=[6,7,8]):
    # Prepare SPI and SSI
    SSI = SSI.sel(time=SSI.time.dt.month.isin(months))
    SSI = SSI.sortby("time").sel(time=slice(start_year, end_year)).shift(time=0)
    SPI = SPI.sortby("time").sel(time=slice(start_year, end_year)).shift(time=0)

    # Initialize array to hold lagged correlations
    lagged_correlation = np.zeros(max_lag)

    # Calculate correation at each lag
    for shift_value in range(0, max_lag):
        lagged_correlation_at_shift = xr.corr(SSI, SPI.shift(time=shift_value), dim='time')
        lagged_correlation[shift_value] = lagged_correlation_at_shift.data
    return lagged_correlation


# Purpose:  Calculate uncertainty bands for Figure 1 using blocked bootstrapping
# Input:    SSI: xarray dataset of soil moisture index (SSI) with dimensions (time, lat, lon)
#           SPI: xarray dataset of precipitation index (SPI) with dimensions (time, lat, lon)
#           max_lag: integer, maximum lag to calculate correlations for (e.g. 90 for 90 day lag)
#           start_year: integer, starting year for analysis (e.g. 1951) -- must be string
#           end_year: integer, ending year for analysis (e.g. 2020) -- must be string
#           months: list of integers, months to include in analysis (e.g. [6,7,8] for June-August)
#           n_reps: integer, number of bootstrap iterations to perform
#           block_size: integer, size of blocks to use in block bootstrap (e.g. 90 for 90 day blocks)
# Output:   Returns an array containing correlations at every lag and iteration. First index correponds to lag, second index corresponds to bootstrap iteration
def figure1_bootstrap_lagging(SSI, SPI, max_lag, start_year, end_year, months=[6,7,8], n_reps=100, block_size=90):
    # Prepare SPI and SSI
    SSI = SSI.sel(time=SSI.time.dt.month.isin(months))
    SSI = SSI.sortby("time").sel(time=slice(start_year, end_year)).shift(time=0)
    SPI = SPI.sortby("time").sel(time=slice(start_year, end_year))

    # Create a block bootstrap for time dimension of SSI
    time_bootstrap = xb.block_bootstrap(SSI.time,
                                        n_iteration=n_reps,
                                        blocks={"time": block_size},
                                        exclude_dims=[[]], 
                                        circular=True)
    
    # Initialize array to hold results
    all_iters = np.zeros((max_lag, n_reps))

    # Loop through bootstrap iterations
    for i in range(n_reps):
        print(i)
        # Filter SSI to have correct time indices for this iteration
        ssi_iteration = SSI.sel(time=time_bootstrap.sel(iteration=i)).shift(time=0)
        # Initialize array to hold lagged correlations for this iteration
        lagged_correlation = np.zeros(max_lag)

        # Loop through lag values
        for shift_value in range(0, max_lag):
            # Shift SPI by current lag, and then select this iterations time indices
            shift_iter = SPI.shift(time=shift_value).sel(time=time_bootstrap.sel(iteration=i))
            # Calculate and store lagged correlation
            lagged_correlation_at_shift = xs.pearson_r(ssi_iteration, shift_iter, dim='time')
            lagged_correlation[shift_value] = lagged_correlation_at_shift.data
        # Store lagged correlations for this iteration in the all_iters array
        all_iters[:, i] = lagged_correlation
    
    # Return the array containing lagged correlations for all iterations
    return all_iters