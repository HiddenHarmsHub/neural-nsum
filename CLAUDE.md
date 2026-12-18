# CLAUDE.md — neural-nsum

## Project
Simulation-based neural inference (NBE + NPE, NeuralEstimators.jl) for aggregated relational
data (ARD) / the Network Scale-Up Method (NSUM). Authors: Rowland G. Seymour and Joseph Marsh,
University of Birmingham (UKRI FLF MR/X034992/1). Preprint: arXiv 2606.03961.
Rejected by JSSAM (JSSAM-2026-101, Nov 2026). The paper **cannot be resubmitted to JSSAM** and
will be rewritten for the *Annals of Applied Statistics* (AoAS). Both authors have agreed the reframing.

## Map
- `src/`: the **NeuralNSUM** package (module `src/NeuralNSUM.jl`).
  - `design.jl`: `ARDDesign`, `ARDData`.
  - `priors.jl`: `NSUMPrior`, `PrevalencePrior`, `BoundedTransform`.
  - `killworth.jl`.
  - `simulators/`: `StandardNSUM`, `SBMNSUM`, `LatentSpaceNSUM`, `RecallSubsetNSUM`, and the P2 models `ClusteredNSUM` (`clustered.jl`) and `SeqRecallNSUM` (`seqrecall.jl`; `community = :latent` gives the combined model, sharing `latent_community` with `clustered.jl`).
  - `esphs.jl`: `load_esphs`, `esphs_design`, `esphs_subdesign`, `ESPHS_INSTRUMENT`.
  - `esphs_dhs.jl`: `load_esphs_dhs(version = :meal | :standard | :both)`, which reads the DHS microdata, and `probe_alters` (the section 5 name-card alters).
  - `features.jl`: `ExpertConfig`/`expert_summaries` (about 47 set-level summaries, computed on the CPU) and `ARDBatch` (X: K×n×B, plus S).
  - `estimators.jl`: `ARDSummaryNetwork` (a nested DeepSet: respondents → clusters → survey, with fixed pooling matrices), `SharedQuantileEstimator` (NBE), `build_npe` (flow on the frozen NBE summary), training, and inference (`posterior_quantiles_batch`, `posterior_draws`; both accept ensembles).
  - `config.jl`: `load_experiment(<config>)`, `save_member`/`load_members`.
  - `assess.jl`: coverage, binned coverage, SBC.
  - `signatures.jl`: the G1 checks.
  - `provenance.jl`: `write_results(path, df)`, which writes a CSV (no sidecar); `provenance()`/`git_commit()`, used for the trained-model metadata.
- `baselines/`: likelihood baselines in Turing (NUTS, ReverseDiff with compiled tapes), kept out of the module because Turing is heavy. Scripts include `baselines/baselines.jl`; `fit_baseline(method, data, prior, model)` returns θ draws on the same scale as the neural estimators.
  - `hmc_standard.jl`: `standard_poisson`, exact for `StandardNSUM(count = :poisson)`. Sufficient statistics; about 25–60 s per fit at n = 500.
  - `hmc_sbm.jl`: `sbm_poisson`, exact for `SBMNSUM(count = :poisson)` (blocks summed out). The n × B mixture is one primitive with a hand-written gradient, recorded as a custom ReverseDiff instruction. **Don't use `ReverseDiff.@grad`/`@grad_from_chainrules` with compiled tapes**: they replay the pullback from the recording pass, which gives wrong gradients (checked). The fit has a two-stage mode search, because chains get stuck in collapsed-block local modes hundreds of nats below the dominant one, often several chains in the same one, which R̂ cannot detect.
  - `tractable.jl`: the competitors `cluster_re` (cluster random-effects NSUM, effects centred across items) and `concave_heap` (concave reporting curve, NegBin, heaping as interval censoring).
  - `published.jl`: the published competitors `zheng_od` (Zheng, Salganik & Gelman 2006) and `laga_corr` (Laga, Bao & Niu 2023), with centred degrees and fixed known prevalences.
  - `seqrecall_exact.jl` + `seqrecall_gibbs.jl`: `seqrecall_exact`, the exact posterior under `SeqRecallNSUM`. Given a respondent's statics, the fatigue state is F = c₀(m + gaps) + s (m earlier estimates, s the sum of earlier enumerated answers), so the regime sum is an exact forward recursion over (m, s); x is summed per cell and heaping is closed-form (lognormal). The sampler is a hand-written two-block Gibbs loop: FFBS draws regimes and true counts exactly, then one AdvancedHMC NUTS step on the 868 continuous parameters (n = 150), with a mode search (the posterior has separated modes, e.g. "under-reported estimates with perfect recall" vs "enumeration with partial recall"). Validated by brute force, by simulator pattern frequencies (test suite) and by a Geweke test (`scripts/14_geweke_seqrecall.jl`).
  - `common.jl`: `run_nuts` (BLAS single-threaded while sampling), `theta_draws`, `hmc_diagnostics_ok`, and `RDPrimitive`/`rd_call`: the way to give an n × K likelihood term an analytic gradient that is correct on compiled tapes. Its constants go through a `Ref`, because ReverseDiff's `capture` copies untracked array inputs, which would freeze arrays updated in place. Anything built from broadcasts over arrays of TrackedReals (e.g. after `vcat`) is traced scalar by scalar and 10–20× slower.
- `config/experiments/*.toml`: one file per experiment (model, design, prior, network, budget, assessment).
  - `test`, `test_esphs_standard` and `test_esphs_seq` are tiny local end-to-end tests; never report them.
  - `pc_standard_sub500`, `pc_sbm_sub500` and `pc_seqrecall_sub150` are the positive controls (an exact posterior is available).
  - `standard_esphs_K4x` (K = 200000, early stopping off) is the standard rung of the ESPHS ladder; `standard_esphs` (K = 50000) over-covered.
  - `pc_sweep_{S,M,L,XL,M_K2x,M_K4x}` is the size/budget sweep. It shares the positive control's test set and reuses its HMC fits (`assess.hmc_from`).
  - `seqrecall_latent_vis_esphs` (main) and `seqrecall_latent_esphs` (h = 0 sensitivity) are the combined-model configs. The config key `stau_max` sets s_τ ~ U(0, stau_max).
  - AoAS follow-up configs (2026-12-18, not yet trained; commands in `slurm/README.md` section 6), all with `[prior] sigma_d = [0.2, 2.5]` and no early stopping:
    - `seqrecall{,_vis,_latent,_latent_vis}_esphs_sd25`: the four response-error models with the wider σ_d prior. `seqrecall_latent_vis_esphs_sd25` is the new primary (`PRIMARY` in `30_paper_figures.jl`).
    - Decomposition, from the primary: `_no_communities`, `_no_cluster_degree`, `_no_recall_bias`, `_no_recall`, `_no_switch`, `_no_item_cluster`, `_no_gap_fatigue`.
    - Sensitivity: `_vis_x2`, `_vis_pooled` (pooled h prior for MSM and IDU), `_dhs_meal`, `_dhs_standard` (design `esphs_dhs`; need `data/DHS` on the cluster). In the lean plan (user, 2026-12-19) only `_dhs_standard` is run; the others, and the competitors on the positive controls, are kept as configs but not submitted, and the paper no longer promises them.
    - Leave-one-out: virtual configs `<base>__loo_<population>` (no file; `load_experiment` builds them with `design.holdout`).
    - Using the visibility data once (2026-12-19, not yet trained; `slurm/README.md` section 7): `seqrecall_latent_vis_esphs_sd25_cross_arm` (h_k prior from the Standard arm only, fitted to the Meal public file) and `seqrecall_latent_probe_esphs_meal_sd25` (the joint model, below; DHS Meal design, needs `data/DHS`).
  - Config options: `[model.fix]` fixes a parameter at a value (aliases in `_FIX_ALIASES`, e.g. `a`, `rho_d`, `psi`, `stau`, `mq`, `kappa_q`, `alpha0`); `gap_fatigue = false` (no fatigue from unmodelled items); `hidden_shift = "visibility_prior" | "visibility_prior_x2" | "visibility_prior_pooled"`; `[prior] sigma_d`; `[design] holdout`. `experiment_data(ex)` returns the data matching a config's design (holdout-permuted, or the DHS version).
- `slurm/`: the HPC job scripts; see `slurm/README.md`. `bash slurm/submit_followup.sh` submits the lean AoAS follow-up plan (57 jobs, about 140 GPU-hours: main, visibility and `_dhs_standard` configs × 5 members, decomposition × 2, leave-one-out × 1 without assessment) in one go, chained with `afterok` dependencies (`DRY_RUN=1` to print). Run it with `bash`: the execute bit is lost in the cluster checkout.
- `R/rwanda_basic_nsum.R`: the basic-NSUM benchmark, with the weighted point estimate fixed.
- `scripts/`: numbered experiment scripts that write to `results/`.
  - `00_timing.jl`: simulation timing.
  - `01_esphs_signatures.jl`: gate G1.
  - `02_prior_predictive.jl`: P2 prior predictive checks at the ESPHS design (`draws.csv`, `summary.csv`, `prior_predictive.png`; no markdown summary).
  - `03_esphs_dhs.jl`: the DHS microdata (both definitions of knowing, and the cluster vs interviewer decomposition).
  - `10_train.jl <config> <member>`: trains one ensemble member, the NBE then the NPE, into `output/models/<config>/member_<m>/`.
  - `11_assess.jl <config>`: G2 (coverage with MC SEs, coverage by λ_k, SBC, TARP, the HMC comparison), written to `results/assess/<config>/`.
  - `12_hmc.jl <config> <task> <ntasks> [method]`: a likelihood baseline on the fixed test set. The config model's exact method goes to `output/hmc/<config>/`, others to `output/baselines/<config>/<method>/` (read by 11_assess as competitors).
  - `05_stau_prior_check.jl`: prior predictive check of s_τ ~ U(0, 1) against U(0, 1.5) for the combined model with the visibility prior (`results/prior_predictive/stau_check.csv`). Under U(0, 1) ESPHS sits at the 94th–96th percentiles of the correlation, first-eigenvalue and overdispersion statistics; this is the recorded reason for the widening.
  - `06_visibility_implied_sizes.jl`: the sizes the probe module implies on its own (N_smoke · g_k/π_smoke), in `results/visibility/implied_sizes.csv`: FSW 53,566, clients 57,821.
  - `07_visibility_cross_arm.jl`: the cross-arm visibility prior (Standard arm only; sd = sampling ⊕ variants ⊕ s_τ ⊕ transfer between definitions, 0.22), in `results/visibility/h_prior_cross_arm.csv`. FSW N(−0.81, 0.64²), clients N(−0.88, 0.71²), close to the same-arm prior.
  - `08_probe_prior_check.jl [config]`: prior predictive check of the joint model at the DHS Meal design, ARD and module statistics (`results/prior_predictive/probe_check.csv`; all 27 covered, percentiles 0.19–0.90).
  - `23_loo.jl [base] [pops]`: leave-one-known-population-out back estimates (basic scale-up always; NBE/NPE when the `<base>__loo_<pop>` members exist), in `results/loo/<base>/`.
  - `24_ppc.jl [configs]`: posterior predictive checks (θ from the NPE, nuisance from the prior, so conservative), in `results/ppc/` (`PPC_OUT` overrides).
  - `25_inference_timing.jl [config]`: CPU inference time per survey (`results/timing/inference_timing.csv`: 2 ms summaries, 0.05 s NBE ensemble, 0.18 s for 4,000 NPE draws).
  - `22_baselines_esphs.jl [methods]`: the baselines fitted to the ESPHS data, written to `results/rwanda/baselines.csv` for the 20_rwanda forest plot.
  - `14_geweke_seqrecall.jl [n] [iterations]`: Geweke joint-distribution test of the exact SeqRecall sampler against the simulator, written to `results/validation/`.
  - `13_sweep_summary.jl [configs]`: collects the network-size and budget sweep (`pc_sweep_*`) into `results/sweep/`.
  - `20_rwanda.jl [configs]`: (`RWANDA_OUT` sets the output directory; each config is applied to `experiment_data(ex)`) applies trained ensembles to ESPHS: NBE/NPE estimates, an OOD check in the learned summary space, and a forest plot against basic NSUM, in `results/rwanda/`.
  - `21_misspec.jl [configs]`: trained-on-A, tested-on-B matrix plus perturbations (top-coding, heaping, transmission), with OOD flag rates, in `results/misspec/`.
  - `30_paper_figures.jl`: Figures 1 (calibration), 2 (prior predictive), 3 (adequacy; plus `fig3_loo` once neural LOO back estimates exist), 4 (Rwanda sizes) and 5 (decomposition: interim from nested pairs, full once `results/rwanda_decomposition/` exists) of the AoAS paper, from the assess and rwanda results, written to `results/paper_figures/` as PDF and PNG plus the plotted values as CSV. Rerun it after 11_assess or 20_rwanda.
  - `31_paper_tables.jl`: the AoAS results tables (Tables 3 and 4; supplement coverage, degree, NPE and misspecification tables), written to `results/paper_figures/tab_results.tex` as commented blocks for pasting. Runs in about 15 s. Rerun it after 11_assess, 20_rwanda or 21_misspec.
  - `hpc_setup.jl setup|check`: the HPC environment and GPU test.
  - `04_visibility_probe.jl`: the empirical prior for the hidden visibility shift h_k, from the section 5 probe alters, written to `results/visibility/h_prior.csv` and read by `visibility_prior()`.
  - `test_hmc.jl`: baseline test: compiled-gradient checks against ForwardDiff, plus short fits of every method.
- `test/runtests.jl`: nesting, marginal prevalence, reproducibility, signatures under the null, the loader, the estimator, and a tiny training run.
- `legacy/`: the code exactly as used for the submitted paper, kept for reproducibility. Do not change its logic. It still runs (`julia --project=. legacy/<script>.jl`) because the data paths resolve to `data/`.
- `docs/paper/`: the manuscripts. `docs/` is gitignored, so none of this is in git.
  - **AoAS draft (active, started 2026-12-04):** `aoas_paper.tex`, `aoas_supplement.tex` (sections S1–S10) and `aoas_references.bib`, built with the copied `imsart.cls`/`imsart.sty`/`spr-ims-nameyear.bst` (`pdflatex`, `bibtex`, `pdflatex` ×2). Results filled on 2026-12-09 and updated on 2026-12-18 from commit 56f9482 (all seven ESPHS models including both combined configs, `standard_esphs_K4x` as the random degree model, Rwanda estimates, OOD and the misspecification matrix); the Rwanda numbers stay provisional until the σ_d prior is settled. Reframed on 2026-12-10 in the statistical language of Maltiel et al. (2015, `docs/nsum-annals.pdf`): models are named random degree, stochastic block, clustered, recall (special case), response and **combined** (primary for ESPHS), arranged as two nested sequences of increasing complexity (barrier-effect and response-error models), never "ladder"/"rung"/"signature"/"standard model"/"sequential model". The prior specification (§6.1) and the prior predictive checks (§6.2) are in the Rwanda section, framed as a coverage requirement on the training distribution (§4.2), not as tuning. On 2026-12-18 the mathematics was rewritten so that every display is introduced and every symbol defined, with clashes removed (heaping probabilities χ₅/χ₁₀, community label b_c, cluster degree effect ξ_c, subpopulation positions w_k with spread σ_w, cluster sizes n_c, exposure rate p̃_ck in place of r_ck, summary-network maps f₁–f₃); the supplement uses the same notation. On 2026-12-18 (second pass) every results placeholder was filled or trimmed and the Discussion written: Figures 3 (adequacy) and 5 (interim decomposition) are in, the s_τ reason comes from `05_stau_prior_check.jl`, inference times from `25_inference_timing.jl`, the N-invariance argument replaces the census note, and pending results (neural LOO, PPC, full decomposition, Standard version, sensitivity, competitors on simulated data, σ_d retrain) are named as limitations in the Discussion and marked `% FOLLOW-UP:` in the source. The user chose interim figures plus prepared HPC runs, and a σ_d retrain with U(0.2, 2.5). Only administrative `\authornote{}`s remain (email/ORCID, repository URL/DOI, acknowledgements, corresponding author, funding wording, AI statement). The authors target at most 25 pages for the main text (AoAS has no hard limit); references start on p23. The indicator is `\ind` (`\mathds{1}`, package dsfont), because `\mathbb{1}` has no glyph in the AMS fonts. `scripts/30_paper_figures.jl` writes Figure 1 (calibration), Figure 2 (prior predictive), Figure 4 (Rwanda sizes) and the supplement's prior predictive tables (`tab_prior_predictive.tex`, pasted into S3) to `results/paper_figures/`; it skips the combined configs until their results exist. Table rows come from `scripts/31_paper_tables.jl` (`tab_results.tex`). The S7 calibration figures are still draft PNGs from `results/`. Copied numbers carry `% source:` comments. imsart forbids `xr`, so the supplement cites main-text numbers through its `\mainlabel` table: update it from `aoas_paper.aux` after renumbering.
  - **Frozen:** `jssam_paper.tex`, `SupplementaryMaterial.tex` and `references.bib` (the JSSAM submission). Don't edit them.
- `docs/revision/`:
  - `rejection.txt`: the reviewer report.
  - `suggested_changes.md`: the critique, plus the designs for the new simulators.
  - `implementation_update.md`: the **master roadmap** (phases P0–P7, gates G1–G3).
- `docs/rwanda_report.pdf`: the ESPHS 2011 data dictionary (World Bank microdata catalog 2883).
- `data/`: the ESPHS public file from networkreporting (n = 2406), plus 22 known-population sizes.
- `data/DHS/`: the ESPHS raw microdata (RWIQ6AFL individual, RWHH6AFL household). It is **gitignored**, because DHS terms forbid redistribution; never commit or publish it. The tests skip it if it is absent.

## Running
- **Setup:** `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
- **Tests:** `julia --project=. -t 4 -e 'include("test/runtests.jl")'`. This takes about 3 minutes. `NEURALNSUM_TEST_TRAIN=0` skips the training test.
- **Scripts:** `julia --project=. -t 8 scripts/<script>.jl`.
- **R benchmark:** `Rscript R/rwanda_basic_nsum.R`. It needs `networkreporting` and `surveybootstrap`, from GitHub (dfeehan).
- **Versions:** Julia **1.12.2**, to match the HPC cluster. A juliaup directory override pins it (`juliaup override set 1.12.2`), and the Manifest was resolved with it, NeuralEstimators 0.1.4, Flux 0.16, and Turing 0.45. Turing 0.45 returns FlexiChains by default, so pass `chain_type = MCMCChains.Chains`.
- **HPC:** SLURM with A100-40 GPUs and CUDA 12.6. Use `slurm/instantiate.sbatch` once (it pins the CUDA 12.6 runtime in the gitignored LocalPreferences.toml), then `slurm/submit.sh <config> [--hmc] [--baseline <method>]...`.
- **Compute:** at the ESPHS design on 14 threads, a training data set (simulation plus expert summaries) costs about 1.6–2.6 ms (`results/timing/`).
  - On CPU the network step dominates: about 2.4 s per batch of 64 at ESPHS, about 0.5 s at n = 500. That's why the GPU is used.
  - On GPU, training is simulation-bound; a `Prefetcher` (prefetch = 4, the default) simulates upcoming batches while the network trains.
  - The clustered simulator and the expert summaries are allocation-light. Garbage collection used to cap thread scaling at about 8 threads.

## Status (2026-12-18)
- **Done:**
  - P0: the package refactor, with the legacy bugs fixed.
  - P1: the ESPHS signature checks (`results/signatures/summary.md`).
  - P2 simulators: `ClusteredNSUM`, `SeqRecallNSUM`, `esphs_sim_prior()`, and prior predictive checks (`results/prior_predictive/summary.csv`).
  - Visibility factor τ_k in `SeqRecallNSUM` (the user chose option 1, 2026-11-30).
  - The combined model, `SeqRecallNSUM(community = :latent)` (2026-12-09), trained and assessed (5 members each, both configs).
  - The DHS microdata loader and analysis (`results/esphs_dhs/summary.md`).
  - The section 5 visibility prior for h (`results/visibility/summary.md`).
  - P3 code: the nested-DeepSet NBE and the NPE on the frozen summary, experiment configs, SLURM scripts, and the G2 assessment. Tested end to end on CPU; the GPU path is untested until the instantiate job runs.
  - HPC runs: the positive controls with HMC, the sweep, all seven ESPHS configs (5 members each, `standard_esphs_K4x` as the standard rung), `22_baselines_esphs.jl`, and `20_rwanda.jl`/`21_misspec.jl` (commit `56f9482`). `30_paper_figures.jl` run locally (2026-12-18). See "HPC results" below.
  - P4 items 1–2, in Turing: the Poisson SBM gold standard (`pc_sbm_sub500`), the tractable competitors `cluster_re` and `concave_heap`, and the published competitors `zheng_od` and `laga_corr`, all validated on simulated data (see `slurm/README.md` for the costs).
  - P4 item 3: the SeqRecall gold standard is an exact Gibbs sampler, not PMCMC: the likelihood is exact up to standard continuous latents. **Paper implication:** this weakens "intractable" for SeqRecall; the honest framing is a bespoke exact sampler costing about an hour per data set against milliseconds for the NBE.
- **Next:** writing up. Open items:
  - Run the AoAS follow-up jobs (`bash slurm/submit_followup.sh`; `slurm/README.md` sections 6 and 7), then rerun `20_rwanda`, `23_loo`, `24_ppc`, `30_paper_figures` and `31_paper_tables` with the `_sd25` names, and replace the `% FOLLOW-UP:` text in the paper.
  - `sbm_poisson` (HMC baseline on ESPHS) did not converge (R̂ 1.053, ESS 161); refit or drop it from the paper.
  - `sbm_esphs` and `seqrecall_vis_esphs` NPEs fail G2 narrowly (over-coverage); a K×4 retrain would probably fix them, as it did for standard.
  - The `standard_esphs` (K = 50000) results are superseded by `standard_esphs_K4x`; keep them only as the budget comparison.
  - Possible follow-ups:
    - a Standard-version design;
    - an interviewer field in `ARDDesign`.
- **Not wanted:**
  - Edits to the frozen JSSAM files.
  - A reviewer-response document: JSSAM is closed.

## G1 findings (ESPHS known populations, `results/signatures/`)
- **Cluster ICC.** The pooled residual ICC is 0.086 (permutation p = 0.001 within region), and every one of the 22 populations is significant. The log-degree ICC is 0.094.
  - This supports the clustered model.
  - Interviewer or cluster response-style effects are an alternative explanation, so the clustered simulator should represent them too.
- **Block structure.** The 2nd and 3rd residual eigenvalues and the spread of the pairwise correlations exceed the NegBin null. First names correlate with each other more than with the occupation items, so give the known populations block structure.
- **Concavity.** The slope is 0.45 (95% CI 0.40–0.50), far below 1, so keep κ.
- **Heaping.** 88% of responses ≥ 10 are multiples of 5, against about 26% under the null. Keep the heaping operator.
- **Position.** The item-level slopes are significant (t ≈ 3, df = 19), but position is confounded with item type. The hidden items are asked last, so p_k is sensitive to how γ is extrapolated.
- **Overdispersion.** The mean ω is about 13.

## P2 findings (`results/prior_predictive/`, 1000 draws per model, ESPHS design)
- **Covered.** The clustered models cover the residual ICC, the correlation spread and the 2nd/3rd eigenvalues. `SeqRecallNSUM` covers the ICC (through the interviewer × item effect) and the heaping.
- **Before the visibility factor, no model covered:**
  - The concavity slope of 0.45. The slope is 0.42 within names and 0.41 within occupations. Mean counts for names are only 0.2–0.5, so almost every answer is an enumeration, and the regime switch and ζ can't produce it.
  - The position slopes.
  - The overdispersion of 13.
- **With visibility:** log τ_k = −ψ log(p_k/p_ref) + s_τ e_k + h·1{hidden} in `SeqRecallNSUM`, as generalized-NSUM visibility, with the reporting curve as in McCormick et al. 2010.
  - `seqrecall` now covers every G1 statistic except the cross-population correlation structure, which the clustered models cover.
  - The known populations identify ψ and s_τ. A hidden population's own e_k and h are prior-only; this is the explicit sensitivity.
  - h defaults to Dirac(0).
- **Combined model** (`seqrecall_latent`, 2026-12-09): SeqRecall plus latent-space community exposure, x_ik ~ Poisson(d_i p_k τ_k r_ck) with r_ck = (a φ_ck + (1−a) p_k)/p_k (Σ_c π_c r_ck = 1, so the estimand is unchanged), and cluster-level degree via ρ_d. a = 0, ρ_d = 0 nests SeqRecall exactly; `community = :none` leaves the random streams of the existing simulators bit-identical.
  - With s_τ ~ U(0, 1.5) and the DHS h_k, it covers all 12 G1 statistics; every other model misses at least two. The only ESPHS data feature near the edge is the hidden share of 12s (97th percentile).
- **The residual ICC divides by a respondent's own LOO degree.** Any respondent-level or cluster-level reporting multiplier, including cluster-level degree (ρ_d), cancels out of it. Only item-specific cluster effects (shared pools, interviewer × item) produce a residual ICC. This is unit-tested.
- **ESPHS degree is lower than the old simulation prior.** Mean log d̂ = 4.2, against `default_sim_prior` μ_d ~ U(5, 6.5). Use `esphs_sim_prior()` (μ_d ~ U(3, 6), log10 p ~ U(−4.5, −1.5)). About 7% of its draws fall below the detection limit (λ_k < 5).

## HPC results (2026-12-18; `results/assess/`, `results/rwanda/`, `results/misspec/`)
- **G2 at the ESPHS design** (5-member ensembles, N = 1000 test sets):

  | config | NBE | NPE |
  |---|---|---|
  | standard_esphs_K4x | PASS (0.037) | PASS |
  | sbm_esphs | PASS | FAIL (over-covers 2 cells, worst 0.049) |
  | clustered_esphs | PASS | PASS |
  | seqrecall_esphs | PASS | PASS |
  | seqrecall_vis_esphs | PASS | FAIL (σ_d at 80%) |
  | seqrecall_latent_esphs | PASS | PASS (TARP 0.040 vs 0.043) |
  | seqrecall_latent_vis_esphs | PASS (0.017) | PASS (0.021) |

  Positive controls: `pc_sbm_sub500` and `pc_seqrecall_sub150` pass both; `pc_standard_sub500` NBE fails narrowly (over-covers μ_d at 80%), NPE passes.
- **Over-coverage of high-contraction models.** `standard_esphs` (K = 50000) over-covered (worst 0.067). K×4 fixed it, but only once early stopping was off: with K_val = 2000 the validation risk is too noisy, and members stopped at epochs 32 and 81, widening the ensemble (worst 0.087). The ensemble averages member quantiles, which cancels member error but keeps its width, so when contraction is about 0.95 the ensemble runs slightly conservative even when members are calibrated. Use full-length training for such models.
- **The combined model costs little precision.** Against `seqrecall_vis_esphs`, the hidden-prevalence 90% widths are within about 2%; only μ_d (0.93 vs 0.80) and σ_d widen. The visibility prior leaves MSM and IDU nearly unidentified (90% width 5.5 and 5.8 on log p, close to the prior), against about 3.3–3.6 for sex workers and clients; with h = 0 all four are about 3.47.
- **Rwanda OOD check** (learned-summary percentile per member; flagged if > 0.99): ESPHS is flagged by 5/5 members for standard_K4x and SBM, 4/5 for clustered, 1/5 for seqrecall, and none for seqrecall_vis or either combined config. The combined models are the only ones with no extreme expert summary; plain seqrecall misses resid_eig2/3 and icc_log_degree.
  - Flagged models extrapolate: standard_K4x NBE medians sit at the prior bound (e.g. sex workers 316,228 = 10^−1.5 × 10⁷, μ_d 5.998 of 6). Figure 4 draws flagged models grey and dashed.
  - Combined with visibility prior (NBE medians per 10 million): sex workers 58,162, MSM 8,787, IDU 11,590, clients 62,782; the MSM and IDU intervals span nearly the whole prior. The NPE agrees.
- **Misspecification** (N = 500 per generator, mean hidden 90% coverage): the combined model with visibility prior covers 0.82–0.95 for every generator and 0.84 under 50% transmission error, where standard, SBM and clustered fall to 0.09–0.14. No dangerous cell (coverage < 0.80 with < 20% flagged) involves a combined model; the dangerous cells are standard/SBM on clustered data and every non-visibility model under transmission error.
- **MCMC for the combined model is deliberately not built.** It would extend the SeqRecall Gibbs sampler with the latent geometry (C × 2 positions, μ_k, u_c), mix badly over the rotation-invariant latent space, and cost days per fit at ESPHS scale. This is part of the argument for simulation-based inference; frame it as impractical, not impossible.

## DHS microdata findings (`results/esphs_dhs/`)
- **Samples:** completed interviews are 2,395 Meal and 2,270 Standard, after dropping the DHS missing code 99.
  - 130 clusters and 40 interviewers. Interviewers are **sex-matched**, and crossed with clusters (about 4 per cluster, about 16 clusters each).
  - Count items are top-coded at 95.
- **The residual ICC is a cluster effect, not an interviewer effect.** Pairs in the same cluster but of opposite sex never share an interviewer, and their residuals still correlate: 0.097 (Meal) and 0.131 (Standard). Same-cluster, same-interviewer pairs give 0.120 and 0.139. Same-interviewer, different-cluster pairs give only about 0.007.
  - So the G1 caveat about interviewers is largely answered: shared alters or local composition, as in the clustered model.
  - Use `interviewer_decomposition(data, survey.qintnum; match = survey.qsex)`.
- **The Standard definition** gives higher degree (mean log d̂ 5.18 vs 4.19), a stronger ICC (0.126) and more concavity (0.365).
  - The ratio of mean reports (Standard / Meal) varies by item: 1.5–3.9 for the known items (median 2.7) and 1.45–2.0 for the hidden ones (IDU 4.9, noisy).
  - So visibility depends on the definition, and the hidden populations gain less from the wider definition.
- **Extra items not yet used:**
  - q302–q329: summation-method degree.
  - Section 5 (q502–q515; the "s" suffix is the Standard version): attributes of the best-known men and women with given names, including MSM, buying or selling sex, and injecting drugs. This could inform hidden visibility.
  - q601–q615: stigma.

## Visibility prior h (`results/visibility/`, section 5 probe alters)
- **Estimator:** a double ratio with an anchor. Women who smoke are both an ARD known population (q205) and a probe attribute of the same female alters.
  - log D_k = log(ARD_k/ARD_smoke) − log(probe_k/probe_smoke); then h_k = log D_k + ψ log(p_k/p_smoke).
  - Degree ratio and card sampling cancel.
  - Men-only groups use the male/female network ratio r, estimated from the name items and the census sex ratio 0.93.
- **FSW and clients:** consistent across both definitions of knowing.
  - h ≈ −0.76 (FSW) and −0.77 (clients), Meal, past 12 months, DK excluded, curve-adjusted. Standard gives −0.81 and −0.88.
  - ARD reports them at about 45% of a known population of the same size.
  - The prior is N(−0.76, 0.61) and N(−0.77, 0.70).
- **MSM and IDU:** weakly informed (4 and 6 yeses), with priors N(−2.11, 1.94) and N(−3.63, 2.50).
  - For them the curve adjustment dominates: without the curve, h ≈ 0 for MSM.
  - The pooled FSW/clients prior N(−0.77, 0.83) is the reported alternative. It is not the default, because it would let the curve inflate their visibility several-fold.
- **Double use of data:** D_k uses f_k, the hidden population's own ARD rate, so a model fitted with this prior uses those responses twice, and f_k largely cancels from the posterior of p_k. The primary model's FSW and client medians (58,200, 62,800) are within 9% of the probe-only sizes (`06_visibility_implied_sizes.jl`). The MSM and IDU medians sit near the prior median of 10,000. The paper says so (§6.1, §6.4, Discussion). The suggested fix, not yet decided: model the probe responses jointly, with an uninformative h prior.
- **Prior principle (user, 2026-12-18):** priors as uninformative as possible, subject to the training data covering ESPHS and similar surveys. Widen, never narrow; h_k is the one informative prior.
- **Joint model** (2026-12-19, the user asked for both fixes): `SeqRecallNSUM(probe = true)` also simulates the section 5 answers as 11 auxiliary per-respondent columns (`ARDDesign.aux_names = PROBE_AUX_NAMES`; `load_esphs_dhs(probe = true)`; `K_total` excludes them, `n_columns` includes them; the network and expert summaries take them). Named people described: min(Pois(d_i q), 2) per sex; yes probability ν_t = π_s c_t (p_k/p_smoke)^(1−ωψ) e^{β_t}, don't-know rate κ_t. h_k ~ U(−6, 2). The identifying assumption is β_t ~ N(0, 0.7²) (degree ratio × best-known selection × assessment accuracy relative to smoking) and ω ~ U(0, 1) (share of the reporting curve in the network), which dominates for MSM and IDU. With `probe = false` nothing changes; in `simulate`, probe draws come after all ARD draws, so ARD columns are identical (tested).
- **How to use it:** `SeqRecallNSUM(hidden_shift_dist = visibility_prior())`. With a vector, the hidden populations get no extra s_τ scatter.
- **Caveats:**
  - h is relative to per-person assessment, which has its own transmission error.
  - Best-known alters are closer ties.
  - The ARD and probe wordings differ, most of all for IDU ("drug users" vs injecting).
  - It is not identified whether the reporting curve belongs to reporting or to the network; that spread is in the sd.

## Revision decisions
- **Reframe.** The paper is about amortised, calibrated inference that makes structural sensitivity analysis cheap. It is not "the only way to fit these models". Both authors have agreed this.
- **Intractability wording.** "Analytically unavailable and difficult to evaluate with standard ARD likelihood-based workflows."
- **Two nested ladders of simulators:**
  - Community: standard ⊂ SBM ⊂ clustered-community. The latent-space geometry is merged into the clustered model.
  - Response: standard ⊂ recall-subset ⊂ sequential enumerate-or-estimate.
- **Estimators.** A shared summary network with a bounded quantile NBE head and an NPE flow head. The NPE reports only if it passes the G2 checks (coverage at 50/80/90/95%, SBC, TARP).
- **Venue.** *Annals of Applied Statistics* (AoAS): an application-led paper built around a detailed ESPHS analysis. See `docs/developments.tex` (compiled to `docs/developments.pdf`; edit the `.tex`, rebuild with `pdflatex` twice).

## Legacy bugs and how the package handles them
- **Hidden-prevalence prior.** The prior actually used was Beta(2,200)/Beta(2,600)/Beta(1,1000) (`legacy/nsum_functions.jl:30`). The paper says Beta(2,50). This prior is `default_sim_prior()`.
- **SBM estimand shift.** For ρ > 1, Σ_b π_b (Mφ)_bk ≠ p_k. `SBMNSUM` now uses the reversible mixing M = λI + (1−λ)1πᵀ, so the marginal prevalence equals p_k exactly. Unit-tested.
- **Quantile construction.** The "cumulative-gap" non-crossing construction is NeuralEstimators' `QuantileEstimator(g=softplus)` default. Cite it; don't claim it.
  - The legacy estimator had no bounds. `SharedQuantileEstimator` learns on the `BoundedTransform` scale, so every quantile stays inside the prior support.
- **HMC baseline.** The legacy "Binomial-independent" HMC was actually Poisson. It is now named Poisson. Its well-specified simulator is `StandardNSUM(count = :poisson)`, with continuous d.
  - The legacy NBE coverage was 95% only, on HMC-converged datasets only. `coverage_summary` now reports 50/80/90/95% with MC SEs.
- **Rwanda inputs.** The legacy Rwanda NBE used 3000 × 50 epochs and no weights or clusters, and set NA to 0. `load_esphs` drops the one NA respondent by default and carries the clusters, weights, region and q-numbers. Top-coding is opt-in, so match it to R (TOPCODE).
- **Legacy encoding.** The legacy encoding appended constant known prevalences and had no n input. Use the `ExpertSummaries` (log n, Killworth summaries) instead.
- **Bootstrap.** The legacy basic-NSUM point estimate was unweighted while the bootstrap was weighted; that alone caused the CIs to miss their point estimates. Now fixed. The `quote(d.hat)` argument turned out to be harmless.
- **ESPHS questionnaire.**
  - Order: known items q201–q225, then q226 (died), then the summation items q302–q329, then the hidden items q402–q405 **last**.
  - Two definitions of "knowing" (`qqtype`): 1 = Standard (acquaintance), 2 = Meal. The public file is the **Meal** version (a slightly different extract, with 10 more respondents). The DHS microdata in `data/DHS/` have both.

## Conventions
- **Questionnaire order:** `ARDDesign.instrument` lists every count item in the order asked. `answer_order(design)` returns the order and the number of unmodelled items before each modelled item; fatigue uses these.
- **Estimators are design-specific:** n, the clusters and the weights are baked into the pooling matrices. They are amortised over θ and data, not over designs. Weighted pooling is off, because the simulators ignore the design weights.
- **The NPE shares the NBE summary network, frozen;** the NBE stands even if the NPE fails G2.
- **Script variables:** don't name a variable `exp` in scripts that include Turing models (it shadows `Base.exp`); use `ex`.
- **Simulator interface** (`SeqRecallNSUM`'s latents also include α_i, β_i, for the Geweke test):
  - `sample_nuisance(model, design, rng)` returns η.
  - `simulate_full(model, θ, η, design, rng)` returns `(Y, latent)`, where `latent` includes `d`.
  - `simulate(model, θ, design; rng)` draws η and returns `Y`.
- **Parameters:** θ = [μ_d, σ_d, log p…] with **natural-log** p. Priors can be stated on p, log10 p or log p.
- **Data layout:** Y is n × (K′ + K), with the known columns first.
- **Seeds:** each script has a fixed seed. Threaded simulation uses a separate seed per data set, so results don't depend on the thread count.
- **Results:** results go in `results/` as CSVs via `write_results` (no provenance sidecars; seeds are constants in each script). Numbers in the paper come from these files by script, never hand-copied.
- **Tests:** every new simulator gets a nesting test, a marginal-prevalence test and a signature test.
- **Terminology:** say "credible interval", never "prediction interval".

## Writing
- Use the `paper-writing` skill.
