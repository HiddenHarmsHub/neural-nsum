#!/bin/bash
# Likelihood baselines (NUTS) on the experiment's fixed test set (CPU only). Each
# array task fits every NTASKS-th data set; 4 chains run on 4 threads. Tasks resume
# from their own output file if resubmitted.
#
#   sbatch [-A account] [-p cpu-partition] slurm/hmc.sbatch <config> [method]
#
# method: standard_poisson | sbm_poisson | cluster_re | concave_heap (default: the
# config model's exact method). Writes output/hmc/<config>/ (exact method) or
# output/baselines/<config>/<method>/. If you change --array, keep it 1-based and
# contiguous: NTASKS is taken from it. At the ESPHS design (n = 2405) a fit takes
# minutes, not seconds; raise --time for cluster_re/concave_heap if needed.
#SBATCH --job-name=nnsum-hmc
#SBATCH --array=1-40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

CONFIG="${1:?usage: sbatch slurm/hmc.sbatch <config> [method]}"
METHOD="${2:-}"
source slurm/env.sh
NTASKS="${NTASKS:-${SLURM_ARRAY_TASK_COUNT:-$SLURM_ARRAY_TASK_MAX}}"
$JULIA --project=. --startup-file=no -t "$THREADS" scripts/12_hmc.jl "$CONFIG" "$SLURM_ARRAY_TASK_ID" "$NTASKS" $METHOD
