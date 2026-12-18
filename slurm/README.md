# Running on the HPC (SLURM, A100-40, CUDA 12.6)

Submit every job from the repository root. Logs go to `logs/`; trained models
and HMC fits go to `output/` (both gitignored); assessment results go to
`results/assess/<config>/`.

## 1. One-off setup

Edit the "site" block of `slurm/env.sh`: how to get Julia 1.12.2 (a module or
juliaup), the depot location, and optionally the CUDA 12.6.0 module. Then:

```bash
mkdir -p logs
sbatch -A <account> -p <gpu-partition> slurm/instantiate.sbatch
```

The job instantiates the Manifest, pins CUDA.jl to CUDA 12.6 (written to
`LocalPreferences.toml`, gitignored), precompiles, and runs a GPU check. The
check is a forward and backward pass of the real summary network, NBE and NPE,
compared with the CPU. The log should end with `GPU check PASSED`.

If GPU nodes have no internet access, run `bash slurm/instantiate.sbatch` on a
login node first (it downloads everything and skips the GPU check), then submit
the job for the check. Alternatively, set `CUDA_LOCAL_TOOLKIT=1` and load the
cluster's CUDA module in `env.sh`, so no CUDA runtime is downloaded.

Rerun the setup whenever `Manifest.toml` changes.

## 2. An experiment

Experiments are `config/experiments/<config>.toml`. The whole pipeline is:

```bash
GPU_OPTS="-A <account> -p <gpu-partition>" CPU_OPTS="-A <account> -p <cpu-partition>" \
    slurm/submit.sh pc_standard_sub500 --hmc       # positive control: train + HMC, then assess
GPU_OPTS="..." slurm/submit.sh clustered_esphs      # other models: train, then assess
```

Without a GPU, add `--cpu`: training and assessment then go to CPU nodes with `CPU_OPTS`
(`train_cpu.sbatch`, `assess_cpu.sbatch`, `USE_GPU=0`):

```bash
CPU_OPTS="-A <account> -p <cpu-partition>" slurm/submit.sh pc_standard_sub500 --cpu --hmc
```

That is practical for the positive controls and the sweep (n ≤ 500: about 3–11 h per member).
At the full ESPHS design (n = 2406) it is more than 2 days per member, so use the GPU there.

`--cpu-assess` trains on the GPU but runs the assessment on a CPU node (`assess_cpu.sbatch`, with
`CPU_OPTS`). The assessment takes minutes on CPUs (3 min for the n ≤ 500 positive controls), so it
need not queue for a GPU. `GPU_OPTS` then applies to training only:

```bash
GPU_OPTS="--time=12:00:00" slurm/submit.sh seqrecall_esphs --cpu-assess
```

Or step by step:

| job | resources | what it does |
|---|---|---|
| `train.sbatch <config>` | array 1–5, 1 GPU + 18 CPUs each (the per-GPU limit), ≤ 24 h | one ensemble member per task: NBE, then NPE on the frozen summary |
| `hmc.sbatch <config> [method]` | array 1–40, 4 CPUs each, ≤ 12 h | NUTS on the first `N_hmc` test sets (resumable); see section 3 |
| `assess.sbatch <config>` | 1 GPU + 16 CPUs, ≤ 4 h | G2 diagnostics, plus the HMC comparison if HMC output exists |
| `train_cpu.sbatch <config>` | array 1–5, 32 CPUs each, ≤ 72 h | as `train.sbatch`, without a GPU |
| `assess_cpu.sbatch <config>` | 32 CPUs, ≤ 12 h | as `assess.sbatch`, without a GPU |
| `analysis_cpu.sbatch <script.jl> [config ...]` | 32 CPUs, ≤ 12 h | as `analysis.sbatch` (section 5), without a GPU |

Resubmit a single failed member with `sbatch --array=<m> slurm/train.sbatch <config>` (or `train_cpu.sbatch`).

## 3. Likelihood baselines

`--hmc` runs the config model's exact method; `--baseline <method>` adds a competitor. Both
go into the assessment's dependency, and `11_assess.jl` reads them (HMC → the gold-standard
comparison; others → `competitors.csv`).

| method | exact for | used as |
|---|---|---|
| `standard_poisson` | `StandardNSUM(count = :poisson)` | gold standard for `pc_standard_sub500`; naive baseline elsewhere |
| `sbm_poisson` | `SBMNSUM(count = :poisson)` | gold standard for `pc_sbm_sub500` (blocks summed out, with a mode search) |
| `seqrecall_exact` | `SeqRecallNSUM` | gold standard for `pc_seqrecall_sub150` (two-block Gibbs: exact FFBS of regimes and true counts + NUTS, with a mode search) |
| `cluster_re` | — | competitor for the clustered models (cluster random-effects NSUM) |
| `concave_heap` | — | competitor for the SeqRecall models (concave curve, heaping as interval censoring) |
| `zheng_od` | — | published competitor for every model: Zheng, Salganik & Gelman (2006) overdispersed NSUM |
| `laga_corr` | — | published competitor for every model: Laga, Bao & Niu (2023) correlated NSUM |

```bash
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_sbm_sub500 --hmc                   # second positive control
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_seqrecall_sub150 --hmc             # third positive control (see the note below)
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh clustered_esphs --baseline cluster_re --baseline standard_poisson --baseline zheng_od
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh seqrecall_esphs --baseline concave_heap --baseline zheng_od
```

Measured cost per fit (4 chains × (1000 + 1000) on 4 threads, 500-respondent subdesign):

| method | per fit | notes |
|---|---|---|
| `standard_poisson` | 0.5–1 min | |
| `sbm_poisson` | 3–5 min | includes the EM starts and 8 exploration chains |
| `cluster_re` | 10–15 min | |
| `concave_heap` | about 20 min | |
| `zheng_od` | about 7 min | |
| `laga_corr` | about 90 min | n × K latents; a few divergences (15 of 4000 draws) are typical |
| `seqrecall_exact` | about 1 h at n = 150 | FFBS-bound (0.2–1.5 s per sweep, up to 6 s for extreme high-degree draws); includes 8 exploration chains |

A fit that misses R̂ < 1.01 or ESS > 400 is refitted once with 2000 warm-up iterations
(about 1.5× the cost). For `standard_poisson` and `sbm_poisson` the refit also switches the
log-degrees from centred to non-centred, and the SBM refit draws 2000 per chain (about 2.5× the
cost); if both attempts fail, the one with the lower R̂ is kept (`scripts/12_hmc.jl`). Fits at the ESPHS design (n = 2405) cost roughly 5× more. The default
array (40 tasks, 5 fits each, 12 h) is enough for everything except `laga_corr` at ESPHS
(about 7–8 h per fit); give it one fit per task:
`sbatch --array=1-200 --time=24:00:00 slurm/hmc.sbatch clustered_esphs laga_corr`.

`seqrecall_exact` on `pc_seqrecall_sub150`: give each fit its own task, since a retry doubles
the cost: `sbatch --array=1-200 --time=24:00:00 slurm/hmc.sbatch pc_seqrecall_sub150`, or use
`submit.sh … --hmc` after editing the array line. Its correctness is checked by
`scripts/14_geweke_seqrecall.jl` (a Geweke joint-distribution test against the simulator), and
its calibration by the HMC coverage that `11_assess.jl` reports on the 200 fits.

To rerun single HMC tasks (for example after a crash), keep the original task count, or the
task fits the wrong data sets. Pass the count through `--export`, because BlueBEAR does not forward
your shell's environment (a plain `NTASKS=40 sbatch …` is ignored, and the job now refuses to run):
`sbatch --export=ALL,NTASKS=40 --array=20 slurm/hmc.sbatch <config> [method]`. A task resumes from its output
file, so data sets it had already finished are skipped.

To fit the baselines to the real ESPHS data for the Rwanda forest plot:
`sbatch -A <account> -p <cpu-partition> -c 4 --time=24:00:00 --wrap "julia --project=. -t 4 scripts/22_baselines_esphs.jl"`
(after `source slurm/env.sh`; or run it on any 4-core machine).

## 4. Size and budget sweep (with the positive control)

```bash
GPU_OPTS="..." CPU_OPTS="..." slurm/submit.sh pc_standard_sub500 --hmc   # note the HMC array job id it prints
GPU_OPTS="..." CPU_OPTS="..." HMC_JOB=<hmc jobid> slurm/submit_sweep.sh
```

This trains one member of each `pc_sweep_*` config (S, M, L and XL networks; M with 2× and 4× the
per-epoch budget), assesses each against the positive control's HMC fits, and writes
`results/sweep/` (table, figure and summary).

## 5. Analyses on trained ESPHS-design ensembles

```bash
sbatch -A <account> -p <gpu-partition> slurm/analysis.sbatch scripts/20_rwanda.jl     # ESPHS estimates, OOD, forest plot
sbatch -A <account> -p <gpu-partition> slurm/analysis.sbatch scripts/21_misspec.jl    # misspecification matrix
```

Both default to the five ladder configs and skip any that are not trained yet. They are mostly
simulation plus light inference, so they also run well on a CPU node, without queueing for a GPU:

```bash
sbatch slurm/analysis_cpu.sbatch scripts/20_rwanda.jl      # 32 CPUs, USE_GPU=0, ≤ 12 h
sbatch slurm/analysis_cpu.sbatch scripts/21_misspec.jl
```

## 6. AoAS follow-up runs (added 2026-12-18)

**The lean plan, in one go (2026-12-19):** `bash slurm/submit_followup.sh` from the repository
root (`DRY_RUN=1` prints its 57 sbatch commands without submitting; no account options are needed,
`train.sbatch` sets its own). It chains everything with `afterok` dependencies: training, then
each config's CPU assessment, then the analyses (on CPU nodes, `analysis_cpu.sbatch`), and logs
every job id in `logs/followup_jobs.tsv`. About 140 GPU-hours: the four main `_sd25` configs, the
cross-arm and joint models and `_dhs_standard` with five members, the seven decomposition configs
with two (Figure 5 compares medians only), and the 22 leave-one-out configs with one and no
assessment. It checks first that the configs, `data/DHS/` and
`results/visibility/h_prior_cross_arm.csv` are present.

Left out of the lean plan (configs kept in case a reviewer asks): `_vis_x2` and `_vis_pooled`
(the joint model's uniform h prior is the limiting case of a wider visibility prior, and pooling
would give MSM and IDU an identification that the survey does not support), `_dhs_meal` (the
public file is the Meal arm, which the primary model already fits) and step 5, the competitors on
the positive controls (the paper now says that their calibration on simulated surveys is not
assessed). The commands below are the full original plan, one by one.

These fill the paper's remaining results: the wider σ_d prior, the decomposition (Figure 5), the
sensitivity analyses, the two definitions of knowing, the leave-one-out back estimates (Figure 3),
the posterior predictive checks and the competitors on simulated surveys. Every new config is in
`config/experiments/*_sd25*.toml`: σ_d ~ U(0.2, 2.5), s_τ ~ U(0, 1.5) for every response-error
model, and no early stopping. At roughly 2 GPU-hours per member (the first five ESPHS models took
48 GPU-hours for 25 members), steps 1–3 are about 30 GPU-hours per member slot, so about 150 for
five members each, and step 4 about 45 GPU-hours with one member per population.

```bash
P=seqrecall_latent_vis_esphs_sd25          # the primary model
# 0. The two *_dhs_* configs need the DHS microdata on the cluster: copy data/DHS/ (RWIQ6AFL,
#    RWHH6AFL) into the checkout. It is gitignored; never commit it.
# 1. Main models with the wider σ_d prior
for c in $P seqrecall_latent_esphs_sd25 seqrecall_vis_esphs_sd25 seqrecall_esphs_sd25; do
    slurm/submit.sh $c --cpu-assess; done
# 2. Decomposition: the primary model with one component at its nested value
for s in no_communities no_cluster_degree no_recall_bias no_recall no_switch no_item_cluster no_gap_fatigue; do
    slurm/submit.sh ${P}_$s --cpu-assess; done
# 3. Sensitivity and the two definitions of knowing
for s in vis_x2 vis_pooled dhs_meal dhs_standard; do slurm/submit.sh ${P}_$s --cpu-assess; done
# 4. Leave-one-out: one virtual config per known population (<base>__loo_<population>, built by
#    load_experiment; no files needed). One member each to start; command-line --array overrides
#    the script's, and --cpu-assess keeps it off the assessment job.
for j in widower nurse.or.doctor male.community.health teacher woman.smoke priest woman.gave.birth \
         muslim incarcerated man.divorced nsengimana murekatete twahirwa mukandekezi nsabimana \
         mukamana ndayambaje nyiraneza bizimana nyirahabimana ndagijimana mukandayisenga; do
    GPU_OPTS="$GPU_OPTS --array=1" slurm/submit.sh ${P}__loo_$j --cpu-assess; done
# 5. Competitors on the positive controls' 200 test surveys (CPU), then reassess to write competitors.csv
for c in pc_standard_sub500 pc_sbm_sub500 pc_seqrecall_sub150; do
    for m in cluster_re concave_heap zheng_od laga_corr; do sbatch $CPU_OPTS slurm/hmc.sbatch $c $m; done; done
# ...when those finish: for c in pc_standard_sub500 pc_sbm_sub500 pc_seqrecall_sub150; do sbatch $CPU_OPTS slurm/assess_cpu.sbatch $c; done
```

When the training jobs have finished, run the analyses (GPU or CPU; each takes minutes to an hour):

```bash
A="sbatch $GPU_OPTS slurm/analysis.sbatch"
$A scripts/20_rwanda.jl standard_esphs_K4x sbm_esphs clustered_esphs \
   seqrecall_esphs_sd25 seqrecall_vis_esphs_sd25 seqrecall_latent_esphs_sd25 $P                 # results/rwanda/
sbatch $GPU_OPTS --export=ALL,RWANDA_OUT=results/rwanda_decomposition slurm/analysis.sbatch scripts/20_rwanda.jl \
   $P seqrecall_latent_esphs_sd25 seqrecall_vis_esphs_sd25 \
   ${P}_no_communities ${P}_no_cluster_degree ${P}_no_recall_bias ${P}_no_recall ${P}_no_switch \
   ${P}_no_item_cluster ${P}_no_gap_fatigue
sbatch $GPU_OPTS --export=ALL,RWANDA_OUT=results/rwanda_sensitivity slurm/analysis.sbatch scripts/20_rwanda.jl \
   $P ${P}_vis_x2 ${P}_vis_pooled ${P}_dhs_meal ${P}_dhs_standard
$A scripts/23_loo.jl $P                                                                         # results/loo/$P/
$A scripts/24_ppc.jl                                                                            # results/ppc/
$A scripts/21_misspec.jl                                                                        # optional: with the new configs as args
```

`20_rwanda.jl` applies each config to the data of
its own design (`experiment_data`). Back on the workstation, point `ALL_MODELS` in
`scripts/30_paper_figures.jl` and the config lists in `scripts/31_paper_tables.jl` at the `_sd25`
names, then rerun both: Figure 5 switches to the full decomposition when
`results/rwanda_decomposition/` exists, and `fig3_loo` is drawn when the back estimates do.

## 7. Using the visibility data once (added 2026-12-19)

The visibility prior of the main configs (`results/visibility/h_prior.csv`) is computed from the
Meal arm's own hidden-population responses, which the model then fits again. Two fixes:

- `seqrecall_latent_vis_esphs_sd25_cross_arm`: the same model with the prior estimated from the
  Standard arm only (`scripts/07_visibility_cross_arm.jl` writes
  `results/visibility/h_prior_cross_arm.csv`; commit it before submitting). Public file, as now.
- `seqrecall_latent_probe_esphs_meal_sd25`: the joint model, `SeqRecallNSUM(probe = true)`. The
  named-acquaintance answers become 11 extra per-respondent columns, h_k ~ U(-6, 2), and the
  identifying assumption is β_t ~ N(0, 0.7²) (`probe_beta_sd`). Fitted to the DHS Meal arm, so
  **it needs data/DHS on the cluster** (gitignored; copy it, never commit it). Its prior
  predictive check is `scripts/08_probe_prior_check.jl` (all 27 statistics covered).

```bash
slurm/submit.sh seqrecall_latent_vis_esphs_sd25_cross_arm --cpu-assess
slurm/submit.sh seqrecall_latent_probe_esphs_meal_sd25 --cpu-assess
# when trained:
sbatch $GPU_OPTS --export=ALL,RWANDA_OUT=results/rwanda_visibility slurm/analysis.sbatch scripts/20_rwanda.jl \
   seqrecall_latent_vis_esphs_sd25 seqrecall_latent_vis_esphs_sd25_cross_arm seqrecall_latent_probe_esphs_meal_sd25
```

About 10 GPU-hours each for five members, as for the other ESPHS configs (the joint model's
simulator adds one pass over the respondents).

## Suggested order

1. `pc_standard_sub500 --hmc`: the positive control. If the NBE cannot match
   HMC's calibration on a well-specified, tractable model, nothing downstream
   is meaningful.
2. `pc_sbm_sub500 --hmc` and `pc_seqrecall_sub150 --hmc`: the second and third positive
   controls, with nuisance structure (community and response ladders).
3. `standard_esphs`, `sbm_esphs`, `clustered_esphs`, `seqrecall_esphs`,
   `seqrecall_vis_esphs`: the ladders at the ESPHS design, with their competitors
   (section 3).

Run `test` locally first (`julia --project=. -t 8 scripts/10_train.jl test 1`) after
any code change; it takes a few minutes on CPU. After changing a baseline, run
`julia --project=. -t 4 scripts/test_hmc.jl` (gradient checks plus short fits, about 5 min).
