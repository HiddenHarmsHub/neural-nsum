#!/bin/bash
# HMC baseline on the experiment's fixed test set (CPU only). Each array task
# fits every NTASKS-th data set; 4 chains run on 4 threads. Tasks resume from
# their own output file if resubmitted.
#
#   sbatch [-A account] [-p cpu-partition] slurm/hmc.sbatch <config>
#
# Writes output/hmc/<config>/task_<k>.bson. If you change --array, keep it 1-based
# and contiguous: NTASKS is taken from it.
#SBATCH --job-name=nnsum-hmc
#SBATCH --array=1-40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

CONFIG="${1:?usage: sbatch slurm/hmc.sbatch <config>}"
source slurm/env.sh
NTASKS="${NTASKS:-${SLURM_ARRAY_TASK_COUNT:-$SLURM_ARRAY_TASK_MAX}}"
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/12_hmc.jl "$CONFIG" "$SLURM_ARRAY_TASK_ID" "$NTASKS"
