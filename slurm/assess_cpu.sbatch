#!/bin/bash
# CPU-only G2 assessment: the same as assess.sbatch, with USE_GPU=0. Inference is cheap
# next to training, but the NPE draws and SBC take longer than on the GPU.
#
#   sbatch [-A account] [-p cpu-partition] --dependency=afterok:<train_jobid> slurm/assess_cpu.sbatch <config>
#
# Writes results/assess/<config>/.
#SBATCH --job-name=nnsum-assess-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

CONFIG="${1:?usage: sbatch slurm/assess_cpu.sbatch <config>}"
source slurm/env.sh
export USE_GPU=0
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/11_assess.jl "$CONFIG"
