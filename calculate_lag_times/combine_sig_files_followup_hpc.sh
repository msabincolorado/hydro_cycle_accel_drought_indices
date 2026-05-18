#!/bin/bash
#SBATCH --job-name=combining_significance_files_block_size90_full1000
#SBATCH --account=ucb791_asc1
#SBATCH --partition=amilan
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --qos=normal
#SBATCH --mail-user=matthew.sabin@colorado.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/alpine/%u/logs/%x/%A/%x-%A.out # Stdout log path (%u=user, %x=job name, %A=job ID, %a=array/task ID)
#SBATCH --error=/scratch/alpine/%u/logs/%x/%A/%x-%A.err # Stderr log path (%u=user, %x=job name, %A=job ID, %a=array/task ID)

echo "Running on host: $(hostname)"
echo "Job started at: $(date)"
echo "Nodes allocated: $SLURM_NODELIST"

module purge
module load anaconda
conda activate lag_env

# Build file list and select file for this task
input_dir=$1
echo "Processing directory: $input_dir"

python -u /projects/masa6503/calculate_lag_times/combine_sig_files_followup.py --input_directory "$input_dir"