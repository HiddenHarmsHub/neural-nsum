#!/bin/bash
# Run an analysis script that applies trained ensembles (GPU optional but faster):
#
#   sbatch [-A account] [-p gpu-partition] slurm/analysis.sbatch scripts/20_rwanda.jl [config ...]
#   sbatch [-A account] [-p gpu-partition] slurm/analysis.sbatch scripts/21_misspec.jl [config ...]
#
# Results go to results/rwanda/ and results/misspec/.
#SBATCH --job-name=nnsum-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out

SCRIPT="${1:?usage: sbatch slurm/analysis.sbatch <script.jl> [args ...]}"; shift
source slurm/env.sh
$JULIA --project=. --startup-file=no -t "$THREADS" "$SCRIPT" "$@"
