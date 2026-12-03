#!/bin/bash
# CPU-only analysis: the same as analysis.sbatch, with USE_GPU=0. Both analyses are mostly
# simulation (the misspecification test sets, the OOD reference sets) plus light inference,
# so CPUs are enough and the job need not queue for a GPU.
#
#   sbatch [-A account] [-p cpu-partition] slurm/analysis_cpu.sbatch scripts/20_rwanda.jl [config ...]
#   sbatch [-A account] [-p cpu-partition] slurm/analysis_cpu.sbatch scripts/21_misspec.jl [config ...]
#
# Results go to results/rwanda/ and results/misspec/.
#SBATCH --job-name=nnsum-analysis-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

SCRIPT="${1:?usage: sbatch slurm/analysis_cpu.sbatch <script.jl> [args ...]}"; shift
source slurm/env.sh
export USE_GPU=0
$JULIA --project=. --startup-file=no -t "$THREADS" "$SCRIPT" "$@"
