#!/bin/bash
# launch_pipeline.sh  -- run this locally, not submitted to SLURM

INPUT_DIR="/scratch/alpine/masa6503/output/drought_indices_hydro_accel/early_period_conf_int/block_size90_full1000"

ARRAY_JOB_ID=$(sbatch --parsable combine_significance_files_alpine.sh "$INPUT_DIR")
echo "Array job submitted: $ARRAY_JOB_ID"

FOLLOWUP_JOB_ID=$(sbatch --dependency=afterok:$ARRAY_JOB_ID combine_sig_files_followup.sh "$INPUT_DIR")
echo "Follow-up job queued: $FOLLOWUP_JOB_ID (waiting on $ARRAY_JOB_ID)"