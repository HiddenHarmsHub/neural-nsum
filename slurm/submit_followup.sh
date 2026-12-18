#!/bin/bash
# Submit every AoAS follow-up job in one go (the lean plan of 2026-12-19; slurm/README.md,
# sections 6 and 7), chained with SLURM dependencies so that each job starts as soon as the jobs
# it needs have finished:
#
#   set 1  training arrays (GPU)
#   set 2  the CPU assessment of each trained config, after its own training array
#          (not for the single-member leave-one-out runs, where it would mean nothing)
#   set 3  the analyses (CPU), each after the jobs whose output it reads
#
#   bash slurm/submit_followup.sh               # submit everything (from the repository root)
#   DRY_RUN=1 bash slurm/submit_followup.sh     # print the sbatch commands only
#   (GPU_OPTS / CPU_OPTS add sbatch options to the GPU / CPU jobs; train.sbatch sets its own
#    account and QOS)
#
# Dependencies are afterok with --kill-on-invalid-dep=yes: if any task of an array fails, the jobs
# that need it are cancelled instead of pending forever. Then rerun the failed member with
#   sbatch --array=<m> slurm/train.sbatch <config>
# and resubmit the cancelled jobs by hand (every job id and its label is in logs/followup_jobs.tsv).
#
# Size: 7 configs x 5 members + 7 decomposition configs x 2 members + 22 leave-one-out members
# = 71 GPU tasks (about 2 GPU-hours each, so about 140 GPU-hours), 14 assessments, 7 analyses.
# Not submitted (configs kept in case a reviewer asks): _vis_x2 and _vis_pooled (the joint model's
# uniform h prior is the limiting case of widening the visibility prior, and pooling would give
# MSM and IDU an identification the survey does not support), _dhs_meal (the public file is the
# Meal arm, which the primary model already fits) and the competitors on the positive controls.
set -euo pipefail
GPU_OPTS="${GPU_OPTS:-}"; CPU_OPTS="${CPU_OPTS:-}"
[[ -f Project.toml && -d slurm ]] || { echo "run from the neural-nsum repository root" >&2; exit 1; }
mkdir -p logs
LOG=logs/followup_jobs.tsv

P=seqrecall_latent_vis_esphs_sd25                                  # the primary model
MAIN=($P seqrecall_latent_esphs_sd25 seqrecall_vis_esphs_sd25 seqrecall_esphs_sd25)
VIS=(${P}_cross_arm seqrecall_latent_probe_esphs_meal_sd25)        # visibility data used once
DEFS=(${P}_dhs_standard)                                           # the Standard definition of knowing
DECOMP=(${P}_no_communities ${P}_no_cluster_degree ${P}_no_recall_bias ${P}_no_recall
        ${P}_no_switch ${P}_no_item_cluster ${P}_no_gap_fatigue)
DECOMP_MEMBERS=1-2                                                 # medians only, so two members
LOO_POPS=(widower nurse.or.doctor male.community.health teacher woman.smoke priest woman.gave.birth
          muslim incarcerated man.divorced nsengimana murekatete twahirwa mukandekezi nsabimana
          mukamana ndayambaje nyiraneza bizimana nyirahabimana ndagijimana mukandayisenga)

# ---- checks before anything is submitted ---------------------------------------
for c in "${MAIN[@]}" "${VIS[@]}" "${DEFS[@]}" "${DECOMP[@]}"; do
    [[ -f config/experiments/$c.toml ]] || { echo "missing config/experiments/$c.toml" >&2; exit 1; }
done
[[ -f results/visibility/h_prior_cross_arm.csv ]] ||
    { echo "missing results/visibility/h_prior_cross_arm.csv (scripts/07_visibility_cross_arm.jl)" >&2; exit 1; }
[[ -d data/DHS/RWIQ6AFL && -d data/DHS/RWHH6AFL ]] ||
    { echo "missing data/DHS (needed by _dhs_standard and the joint model); copy it, never commit it" >&2; exit 1; }

# ---- helpers ---------------------------------------------------------------------
# sub <label> <sbatch arguments...>: submit, log "id<TAB>label", print the job id
sub() {
    local label=$1; shift
    if [[ -n "${DRY_RUN:-}" ]]; then echo "sbatch $*" >&2; echo "{$label}"; return; fi
    local id; id=$(sbatch --parsable "$@"); id=${id%%;*}
    printf '%s\t%s\n' "$id" "$label" >> "$LOG"
    echo "$id"
}
# after <job id>...: an afterok dependency on all of them
after() { local d=afterok; for j in "$@"; do d+=":$j"; done; echo "--dependency=$d --kill-on-invalid-dep=yes"; }
declare -A ASSESS TRAIN
# train <config> [extra sbatch options]: training array, then its CPU assessment
train() {
    local c=$1; shift
    TRAIN[$c]=$(sub "train $c" $GPU_OPTS "$@" slurm/train.sbatch "$c")
    ASSESS[$c]=$(sub "assess $c" $CPU_OPTS $(after "${TRAIN[$c]}") slurm/assess_cpu.sbatch "$c")
}
assessed() { local ids=(); for c in "$@"; do ids+=("${ASSESS[$c]}"); done; after "${ids[@]}"; }
AN=slurm/analysis_cpu.sbatch                                       # 32 CPUs, 12 h, no GPU queue

[[ -n "${DRY_RUN:-}" ]] ||
    echo "# $(date -Iseconds) followup submission, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)" >> "$LOG"

# ---- set 1 and 2: training, then assessment ------------------------------------------
# the headline models first, so that they reach the front of the queue first
for c in "${MAIN[@]}" "${VIS[@]}" "${DEFS[@]}"; do train "$c"; done
for c in "${DECOMP[@]}"; do train "$c" --array=$DECOMP_MEMBERS; done   # command-line --array wins
# leave-one-out: one member each and no assessment (23_loo.jl labels its NPE rows "unassessed")
LOO_TRAIN=()
for j in "${LOO_POPS[@]}"; do
    LOO_TRAIN+=("$(sub "train ${P}__loo_$j" $GPU_OPTS --array=1 slurm/train.sbatch "${P}__loo_$j")")
done

# ---- set 3: analyses, each after the jobs whose output it reads -----------------------------
sub "rwanda main" $CPU_OPTS $(assessed "${MAIN[@]}") $AN scripts/20_rwanda.jl \
    standard_esphs_K4x sbm_esphs clustered_esphs seqrecall_esphs_sd25 seqrecall_vis_esphs_sd25 \
    seqrecall_latent_esphs_sd25 $P > /dev/null                                   # results/rwanda/
sub "rwanda decomposition" $CPU_OPTS $(assessed "${MAIN[@]:0:3}" "${DECOMP[@]}") \
    --export=ALL,RWANDA_OUT=results/rwanda_decomposition $AN scripts/20_rwanda.jl \
    $P seqrecall_latent_esphs_sd25 seqrecall_vis_esphs_sd25 "${DECOMP[@]}" > /dev/null
sub "rwanda definitions" $CPU_OPTS $(assessed $P "${DEFS[@]}") \
    --export=ALL,RWANDA_OUT=results/rwanda_sensitivity $AN scripts/20_rwanda.jl $P "${DEFS[@]}" > /dev/null
sub "rwanda visibility" $CPU_OPTS $(assessed $P "${VIS[@]}") \
    --export=ALL,RWANDA_OUT=results/rwanda_visibility $AN scripts/20_rwanda.jl $P "${VIS[@]}" > /dev/null
sub "loo" $CPU_OPTS $(after "${ASSESS[$P]}" "${LOO_TRAIN[@]}") $AN scripts/23_loo.jl $P > /dev/null   # results/loo/$P/
sub "ppc" $CPU_OPTS $(assessed "${MAIN[@]}") $AN scripts/24_ppc.jl > /dev/null                         # results/ppc/
# misspecification matrix with the sd25 models (overwrites results/misspec/ on the cluster)
sub "misspec" $CPU_OPTS $(assessed "${MAIN[@]}") $AN scripts/21_misspec.jl \
    standard_esphs_K4x sbm_esphs clustered_esphs seqrecall_esphs_sd25 seqrecall_vis_esphs_sd25 \
    seqrecall_latent_esphs_sd25 $P > /dev/null

if [[ -n "${DRY_RUN:-}" ]]; then echo "dry run: nothing submitted" >&2
else echo "submitted; job ids and labels in $LOG (squeue -u \$USER to watch)"; fi
