## hydro_cycle_accel_drought_indices
Public repository to accompany publication of "Assessing summertime hydrological cycle acceleration through drought indices." 

## Citation
If you use this code, please cite:

## Usage
This describes how and in what order to run the scripts/notebooks in to replicate the findings and figures of the paper. Note that to avoid publishing large datasets, much of this code is designed to run on small pieces of data as examples.

1) run calculate_indices/calculate_drought_indices.py to take ERA5-Land daily data across CONUS and produce drought indices (SPI-30 and SPI-90 as well as SSI-30).
2) run figure_creation/figure1.ipynb to replicate Figure 1 from the paper.
3) run calculate_lag_times/lag_time_calculations.py to calculate the lag times between SPI-30/SPI-90 and SSI-30. Note that this script runs in parallel, as it processes a large number of files.
4) run significance_of_peak.py to generate the bootstrapped confidence interval around the correlation at zero lag to analyze the significance of the peak
5) run figure_creation/figure2.ipynb to replicate Figure 2 from the paper.
6) run random_forest_analysis/pre_processing_covariate_data.ipynb to preprocess ERA5-Land data for the covariate analysis
7) run random_forest_analysis/single_variable_random_forest.ipynb and random_forest_analysis/single_variable_random_forest.ipynb to generate Figures 3 and 4 of the paper. Note that these scripts are the same as figure_creation/figure3.ipynb and figure4.ipynb
8) run calculate_lag_times/early_period_confidence_interval_bootstrap.py. Note that running this code locally (even in parallel) is a huge computational load to process all data. An accompanying high-performance-computing compatible script and shell script is provided in calculate_lag_times/early_period_conf_int_hpc.py and calculate_lag_times/early_period_conf_int_hpc.sh
9) run calculate_lag_times/launch_combining_significance_hpc.sh. This will run the the calculate_lag_times/combining_significance_files_hpc.py and calculate_lag_times/combine_sig_files_followup_hpc.py in the HPC environment, performing the post-processing of the bootstrapped iterations, allowing for the eventual calculation of the confidence interval around the response time in the early period
10) run figure_creation/figure5.ipynb to replicate Figure 5 from the paper
11) run ncei_regional_analysis/regional_aggregation_precip_soil_moisture.ipynb to aggregate precip and soil moisture up to the NCEI regional level. Note that the data for this is not actually provided, due to the large size, but the eventual outputs are included
12) Run ncei_regional_analysis/calculate_regional_indices_and_lag.ipynb to process the data into the correct format to produce figures 6 and 7
13) Run figure_creation/figure6.ipynb and figure_creation/figure7.ipynb to replicate Figures 6 and 7 from the paper.

## Data
Data is from ERA5-Land. Data for the random_forest analysis is provided. For the rest of the analysis, users must download daily total precip and soil moisture (top meter of soil) from ECMWF

## Contact
Contact Matthew Sabin (matthew.sabin@colorado.edu)