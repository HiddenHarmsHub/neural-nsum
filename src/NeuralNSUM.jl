"""
    NeuralNSUM

Simulation-based neural inference for aggregated relational data (ARD) and the
Network Scale-Up Method (NSUM).

Parameter convention used throughout the package: the estimand is
`θ = [μ_d, σ_d, log p_1, …, log p_K]`, with **natural-log** hidden prevalences.
Priors may be stated on `p` or on `log10 p`, but they are always converted to
this scale internally.

Every simulator implements the [`ARDModel`](@ref) interface:

    sample_nuisance(model, design, rng)          -> η::NamedTuple
    simulate_full(model, θ, η, design, rng; Y)   -> (Y::Matrix{Int}, latent::NamedTuple)
    simulate(model, θ, design; rng, Y)           -> Y::Matrix{Int}   (draws η)

(`Y` optional: a buffer to fill in place instead of allocating.)

`Y` is `n × (K′ + K)`, with the known-population columns first and the hidden
columns after them.
"""
module NeuralNSUM

using Random, Statistics, LinearAlgebra, Printf, Dates, TOML
using Distributions
using DataFrames, CSV, BSON
using Flux
using Flux: batched_mul
using MLUtils: MLUtils, numobs, getobs
using NeuralEstimators
using NeuralEstimators: PosteriorEstimator, sampleposterior

include("design.jl")
include("priors.jl")
include("killworth.jl")
include("simulators/common.jl")
include("simulators/standard.jl")
include("simulators/sbm.jl")
include("simulators/latentspace.jl")
include("simulators/recall_subset.jl")
include("simulators/clustered.jl")
include("simulators/seqrecall.jl")
include("esphs.jl")
include("esphs_dhs.jl")
include("features.jl")
include("estimators.jl")
include("assess.jl")
include("signatures.jl")
include("provenance.jl")
include("config.jl")

# design / data
export ARDDesign, ARDData, toy_design, K_known, K_hidden, K_total, K_aux, n_columns, aux_block, nclusters,
       known_block, hidden_block, with_design, subset_respondents, answer_order, cluster_index
# priors
export NSUMPrior, PrevalencePrior, default_sim_prior, esphs_sim_prior, expected_hidden_counts,
       sample_theta, sample_thetas,
       parameter_bounds, parameter_names, nparams, prior_quantiles,
       BoundedTransform, to_unbounded, from_unbounded
# simulators
export ARDModel, StandardNSUM, SBMNSUM, LatentSpaceNSUM, RecallSubsetNSUM,
       ClusteredNSUM, SeqRecallNSUM, visibility_prior,
       sample_nuisance, simulate_full, simulate, simulate_data, model_name
# Killworth
export killworth_degrees, killworth_degrees_loo, killworth_prevalence
# ESPHS
export load_esphs, load_esphs_dhs, read_dhs_fixed, probe_alters, probe_aux_columns, PROBE_AUX_NAMES, PROBE_TARGETS, probe_yes_probabilities, esphs_design, esphs_subdesign, esphs_holdout, ESPHS_QNUM, ESPHS_HIDDEN, ESPHS_INSTRUMENT
# features / estimators
export encode, ExpertConfig, expert_summaries, expert_names, ARDBatch, ard_batch,
       ARDSummaryNetwork, SharedQuantileEstimator, Frozen, pooling_matrices, pilot_standardisation,
       Prefetcher, stop!,
       build_summary_network, build_quantile_estimator, build_npe, build_posterior_estimator,
       DEFAULT_PROBS, make_sampler, make_simulator, simulate_test_set,
       train_quantile_estimator, train_npe,
       posterior_quantiles, posterior_quantiles_batch, posterior_draws, summary_features, use_cuda!
# assessment
export central_levels, interval_at, coverage_summary, binned_coverage, point_metrics,
       contraction, sbc_ranks, sbc_uniformity, tarp, draws_to_quantiles,
       OODReference, ood_reference, ood_percentile
# experiment configs and trained members
export load_experiment, experiment_data, model_dir, build_nbe_from_config, build_npe_from_config,
       save_member, load_member, load_members
# signatures
export known_residuals, oneway_icc, cluster_icc, residual_correlation,
       residual_eigen, concavity, heaping_profile, position_effects,
       overdispersion, signature_statistics, fit_null_model, null_signatures,
       interviewer_decomposition
# provenance
export provenance, write_results, git_commit

end
