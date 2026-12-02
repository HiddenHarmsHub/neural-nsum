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
# contiguous: NTASKS is taken from it (otherwise pass --export=ALL,NTASKS=<N>; see below). At the ESPHS design (n = 2405) a fit takes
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
# NTASKS (the stride between a task's data sets) comes from the array when it is a full 1..N
# array. For anything else (e.g. rerunning one task) it must be passed explicitly, and through
# --export: BlueBEAR does not forward the submitting shell's environment, so a plain
# "NTASKS=40 sbatch ..." is silently ignored and the task would fit the wrong data sets.
if [[ -z "${NTASKS:-}" ]]; then
    if [[ "${SLURM_ARRAY_TASK_MIN:-1}" == 1 && "${SLURM_ARRAY_TASK_COUNT:-}" == "${SLURM_ARRAY_TASK_MAX:-}" ]]; then
        NTASKS="$SLURM_ARRAY_TASK_COUNT"
    else
        echo "error: --array=${SLURM_ARRAY_TASK_MIN:-?}-${SLURM_ARRAY_TASK_MAX:-?} is not a full 1..N array, so the task count is unknown." >&2
        echo "Pass it explicitly, e.g. sbatch --export=ALL,NTASKS=40 --array=20 slurm/hmc.sbatch <config>" >&2
        exit 1
    fi
fi
echo "HMC task $SLURM_ARRAY_TASK_ID of $NTASKS"
# --gcthreads=1: no parallel GC marking. Two pc_standard_sub500 tasks segfaulted inside Julia
# 1.12's parallel GC mark loop (gc_mark_loop_parallel) while sampling with ReverseDiff tapes on
# 4 threads (2026-12-02); the draws are deterministic, so this changes nothing but stability.
# Julia occasionally dies of heap corruption during threaded NUTS with ReverseDiff tapes (4 of
# about 120 tasks on 2026-12-02, also with --gcthreads=1). Fits are saved after every data set
# and are deterministic, so rerun up to 3 times; each rerun resumes from the output file.
for attempt in 1 2 3; do
    $JULIA --project=. --startup-file=no --gcthreads=1 -t "$THREADS" scripts/12_hmc.jl "$CONFIG" "$SLURM_ARRAY_TASK_ID" "$NTASKS" $METHOD && exit 0
    status=$?
    echo "Julia exited with status $status (run $attempt of 3)" >&2
done
exit $status
