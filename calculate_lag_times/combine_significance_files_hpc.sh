#!/bin/bash
#SBATCH --job-name=combining_significance_files_block_size90_full1000
#SBATCH --account=ucb791_asc1
#SBATCH --partition=amilan
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --qos=normal
#SBATCH --mail-user=matthew.sabin@colorado.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --time=00:10:00
#SBATCH --array=0-199            # Replace N with number of files minus 1
#SBATCH --output=/scratch/alpine/%u/logs/%x/%A/%x-%A-%a.out # Stdout log path (%u=user, %x=job name, %A=job ID, %a=array/task ID)
#SBATCH --error=/scratch/alpine/%u/logs/%x/%A/%x-%A-%a.err # Stderr log path (%u=user, %x=job name, %A=job ID, %a=array/task ID)

echo "Running on host: $(hostname)"
echo "Job started at: $(date)"
echo "Nodes allocated: $SLURM_NODELIST"
echo "Number of tasks: $SLURM_NTASKS"

module purge
module load anaconda
conda activate lag_env

# Build file list and select file for this task
task_id=$SLURM_ARRAY_TASK_ID
input_dir=$1
echo "Processing iteration: $task_id"

python -u /projects/masa6503/calculate_lag_times/combining_significance_files_alpine.py --task_id "$task_id" --input_directory "$input_dir"