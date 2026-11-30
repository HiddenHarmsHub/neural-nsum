#!/bin/bash
# G2 assessment of a trained ensemble (and the HMC comparison if
# output/hmc/<config>/ exists). Run it after training (and HMC) finish:
#
#   sbatch [-A account] [-p gpu-partition] --dependency=afterok:<train_jobid> slurm/assess.sbatch <config>
#
# Writes results/assess/<config>/.
#SBATCH --job-name=nnsum-assess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out

CONFIG="${1:?usage: sbatch slurm/assess.sbatch <config>}"
source slurm/env.sh
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/11_assess.jl "$CONFIG"
