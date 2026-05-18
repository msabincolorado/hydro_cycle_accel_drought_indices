#!/bin/bash
#SBATCH --job-name=early_period_lag_blocksize60_first_500
#SBATCH --account=ucb791_asc1
#SBATCH --partition=amilan
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --qos=normal
#SBATCH --mail-user=matthew.sabin@colorado.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --time=16:00:00
#SBATCH --array=0-271             # Replace N with number of files minus 1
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
FILES=(/scratch/alpine/masa6503/data/drought_indices_hydro_accel/SSI30/SSI*.nc)
FILE=${FILES[$SLURM_ARRAY_TASK_ID]}

echo "Processing file: $FILE"

python -u /projects/masa6503/calculate_lag_times/early_period_conf_int_alpine.py --file "$FILE"