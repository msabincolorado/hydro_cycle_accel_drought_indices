import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
import os
import math
from functools import partial

# Purpose: Fit parameters for a gamma distribution given a set of values
# Input:   values: list of values to fit
#               method: method to use for fitting, default is "MLE" (Maximum Likelihood Estimation), can also use "MM" (Method of Moments)
# Output:  Dataset with shape, loc, scale, and p_zero (proportion of zero values) for the fitted gamma distribution           
def param_fit(values, method="MLE"):
    try:
        # Clip values to ensure they are non-negative, as gamma distribution is only defined for non-negative values
        values = values.data.clip(min=0) 
        # Drought indices (e.g. SPI) often fit by excluding zero values in the distribution fitting, and adding in p_zero later
        # Here we calculate p_zero, and then check if we have enough non-zero values to fit a distribution. If not, we return NaN for all parameters
        p_zero=values[values==0].shape[0]/values.shape[0]
        values = values[values!=0]
        if values.shape[0]<4 or p_zero==1:
            return xr.Dataset({'shape': ([], np.nan),
                               'loc': ([], np.nan),
                               'scale': ([], np.nan),
                               'p_zero': ([], np.nan)})
        elif all(np.isnan(values)) or np.all(values == values[0]):
            return xr.Dataset({'shape': ([], np.nan),
                               'loc': ([], np.nan),
                               'scale': ([], np.nan),
                               'p_zero': ([], np.nan)})
        # If we have enough data, fit the gamma distribution using the specified method, and return the parameters along with p_zero
        else:
            if method == "MLE":
                params=stats.gamma.fit(values[~np.isnan(values)], method=method, floc=0)
            else:
                params=stats.gamma.fit(values[~np.isnan(values)], floc=0, method="MM")
            return xr.Dataset({'shape': ([], params[0]),
                               'loc': ([], params[1]),
                               'scale': ([], params[2]),
                               'p_zero': ([], p_zero)})
    
    # If any error occurs during fitting, return NaN for all parameters
    except:
        return xr.Dataset({'shape': ([], np.nan),
                           'loc': ([], np.nan),
                           'scale': ([], np.nan),
                           'p_zero': ([], np.nan)})

# Purpose: Calculate final drought index scores (essentially z-scores) for a given set of values and parameters for a gamma distribution
# Input:   values: list of values to fit
#          shape: shape parameter of the fitted gamma distribution
#          loc: location parameter of the fitted gamma distribution
#          scale: scale parameter of the fitted gamma distribution
#          p_zero: proportion of zero values in the original data, used to adjust CDF to account for zero values
# Output:  Drought index values for the input values, calculated as the z-score corresponding to the p_zero adjusted CDF of the gamma distribution
def calculate_zscore(values, shape, loc, scale, p_zero):
    # Clip values to ensure they are non-negative, as gamma distribution is only defined for non-negative values
    values=values.clip(min=0)
    # Calculate cdf value for each value using fitted gamma parameters
    try:
        cdf = stats.gamma.cdf(values, shape, loc, scale)
    except:
        cdf = np.full(len(values), np.nan)

    # Adjust cdf to account for p_zero, and then calculate z-score using inverse normal dist
    p_zero_adjusted_cdf = p_zero + (1 - p_zero) * cdf
    try:
        score = stats.norm.ppf(p_zero_adjusted_cdf)
    except:
        score = np.full(len(values), np.nan)
    return score


# Purpose: Given a gridded xarray dataset of daily data, calculate drought index scores at each grid cell/timestep
# Input:   daily_data: xarray Dataset containing daily data for the variable of interest, with dimensions of time, latitude, and longitude
#          rolling_period: accumulation period for drought index 
#          var_name: name of the variable in the dataset to calculate scores for
#          month_selection: list of months to include in the calculation (e.g. [6, 7, 8] for June, July, August)
#          method: method to use for fitting the gamma distribution, default is "MLE" (Maximum Likelihood Estimation), can also use "MM" (Method of Moments)
# Output:  xarray Dataset of drought index scores for each grid cell and time step, with the same dimensions as the input dataset
def daily_data_zscore_wrapper_area(daily_data, rolling_period, var_name, month_selection, method='MLE', point=False):
    # Calculate rolling sum if necessary, sorting by time first
    if(rolling_period!=0):
        daily_data_rolling = daily_data.sortby('time')[var_name].rolling(time=rolling_period, center=False).sum()
    else:
        daily_data_rolling = daily_data.sortby('time')[var_name]
    
    # Set up structure of xarray so that parameters for each month_day_lat_lon combo can be calculated
    daily_data_rolling = daily_data_rolling.sel(time=daily_data_rolling['time'].dt.month.isin(month_selection))
    daily_data_rolling = daily_data_rolling.assign_coords(month=('time', daily_data_rolling.time.dt.month.data),
                                                        day=('time', daily_data_rolling.time.dt.day.data),
                                                        year=('time', daily_data_rolling.time.dt.year.data))
    daily_data_rolling = daily_data_rolling.set_index(time=('month', 'day', 'year')).unstack('time')

    # Calculate parameters for each month_day_lat_lon combo
    param_fit_partial = partial(param_fit, method=method)
    if point:
        param_set = daily_data_rolling.stack(month_day_lat_lon=('month', 'day')).groupby('month_day_lat_lon').map(param_fit_partial).unstack('month_day_lat_lon')
    else:
        param_set = daily_data_rolling.stack(month_day_lat_lon=('month', 'day', 'latitude', 'longitude')).groupby('month_day_lat_lon').map(param_fit_partial).unstack('month_day_lat_lon')
    daily_data_rolling, param_set  = xr.align(daily_data_rolling, param_set)

    # Calculate dourhgt index score for each gridcell/timestep using fit gamma parameters and the calculate_zscore function
    zscore_calc = xr.apply_ufunc(
        calculate_zscore,  
        daily_data_rolling, 
        param_set.shape,
        param_set['loc'],
        param_set.scale,
        param_set.p_zero,
        vectorize=True,  
        input_core_dims=[['year'], [], [], [], []],  
        output_core_dims=[['year']], 
        output_dtypes=[float],
    )

    # Create a new time coordinate from the year, month, and day
    zscore_calc = zscore_calc.stack(time=['year', 'month', 'day'])
    time_coord = pd.to_datetime(dict(
        year=zscore_calc['year'].values,
        month=zscore_calc['month'].values,
        day=zscore_calc['day'].values),
        errors='coerce'  
    )
    zscore_calc = zscore_calc.drop_vars({'month', 'day', 'year', 'time'})
    zscore_calc = zscore_calc.assign_coords(time=('time', time_coord))
    zscore_calc = zscore_calc.where(zscore_calc.time.isnull() == False, drop=True)

    # Return the final dataset of drought index scores, with dimensions of time, latitude, and longitude
    return zscore_calc


# Purpose:  Given a filename for a gridded xarray dataset of daily soil moisture data, calculate drought index scores at each grid cell/timestep and save to a new netCDF file. 
#           This function is designed to be used in parallel processing across multiple files.
# Input:   data_filename: xarray Dataset containing daily data for the variable of interest, with dimensions of time, latitude, and longitude
#          output_dir: directory to save output netCDF file containing drought index scores
#           input_dir: directory containing input netCDF file specified by data_filename
#         index_type: type of drought index to calculate, either "SPI" (Standardized Precipitation Index) or "SSI" (Standardized Soil Moisture Index)
#          accum_period: accumulation period for drought index calculation (e.g. 30 for 30-day SPI/SSI)
# Output:  xarray Dataset of drought index scores for each grid cell and time step, with the same dimensions as the input dataset
def file_to_drought_index(data_filename, output_dir, input_dir, index_type="SPI", accum_period=30):
    # Make output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Determine variable name in dataset based on index type
    if index_type=="SPI":
        var_name="tp"
    elif index_type=="SSI":
        var_name="swvl3"
    else:
        print("Invalid index type specified. Must be 'SPI' or 'SSI'.")
        return
    
    # Calculate drought index scores for the input file
    try:
        # Open file
        lat_lon_slice = xr.open_dataset(
            input_dir + data_filename, engine='netcdf4')
        # If all values are the same (e.g. all NAs), skip this file
        if len(np.unique(lat_lon_slice[var_name].values)) <= 1:
            return
        
        # Collect location data for file naming purposes
        min_Lat = np.min(lat_lon_slice.latitude.data.min())
        min_Lon = np.min(lat_lon_slice.longitude.data.min())
        max_Lat = np.max(lat_lon_slice.latitude.data.max())
        max_Lon = np.max(lat_lon_slice.longitude.data.max())
        filename = f"{index_type}_{accum_period}_latLonChunk_{min_Lat}_{min_Lon}.nc"

        # If output file already exists, skip processing this file
        if os.path.exists(output_dir + filename):
            return
        
        # Calculate drought index scores and save to new netCDF file, with error handling to skip files that cause issues during processing
        try:
            z_score = daily_data_zscore_wrapper_area(lat_lon_slice, accum_period, var_name, 
                                                     month_selection=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], method='MLE')
            z_score.to_netcdf(output_dir + filename)
            print(filename + "done")

        # Error handling
        except Exception as e:
            print(
                f"An error occurred while running min lat {min_Lat} min long {min_Lon} max lat {max_Lat} max long {max_Lon}")
        del lat_lon_slice
    except:
        print(f"Error loading {data_filename}")

