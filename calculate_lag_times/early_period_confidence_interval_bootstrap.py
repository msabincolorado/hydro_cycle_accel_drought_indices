import xarray as xr
import numpy as np
import os
from glob import glob
import xbootstrap
from functools import partial
import multiprocessing as mp
import warnings
import xskillscore as xs
import time
import gc
import argparse
import lag_time_calculation_functions as ltcf

if __name__ == '__main__':
    warnings.simplefilter("ignore", category=RuntimeWarning)
    # Parameters for the analysis
    spi_accum=30
    ssi_accum=30
    n_iterations = 500
    months = [6,7,8]
    blocksize=90

    # File directory for SPI data
    spi_dir = f""
    files = glob(spi_dir + "/*.nc")
    files_r = files[::-1]  

    # Output directory
    output_dir = f"/Users/masa6503/repos/hydro_cycle_accel_drought_indices/data/drought_index_files/significance_of_lag_change" # change to your desired output directory
    os.makedirs(output_dir, exist_ok=True)
    

    # Use 6 cores
    nump=5
    with mp.Pool(nump,maxtasksperchild=1) as pool: 
        func = partial(ltcf.early_period_confidence_interval, ssi_accum=ssi_accum, spi_accum=spi_accum, output_dir=output_dir, blocksize=blocksize)
        pool.map(func, files_r)