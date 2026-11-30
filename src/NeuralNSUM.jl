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
    simulate_full(model, θ, η, design, rng)      -> (Y::Matrix{Int}, latent::NamedTuple)
    simulate(model, θ, design; rng)              -> Y::Matrix{Int}   (draws η)

`Y` is `n × (K′ + K)`, with the known-population columns first and the hidden
columns after them.
"""
module NeuralNSUM

using Random, Statistics, LinearAlgebra, Printf, Dates, TOML
using Distributions
using DataFrames, CSV
using Flux
using NeuralEstimators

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

# design / data
export ARDDesign, ARDData, toy_design, K_known, K_hidden, K_total, nclusters,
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
export load_esphs, load_esphs_dhs, read_dhs_fixed, probe_alters, esphs_design, esphs_subdesign, ESPHS_QNUM, ESPHS_HIDDEN, ESPHS_INSTRUMENT
# features / estimators
export encode, encode_batch, ExpertSummaries, SharedQuantileEstimator,
       build_quantile_estimator, build_posterior_estimator, DEFAULT_PROBS,
       make_sampler, make_simulator, train_quantile_estimator,
       posterior_quantiles, posterior_quantiles_batch
# assessment
export central_levels, interval_at, coverage_summary, binned_coverage, point_metrics,
       contraction, sbc_ranks, draws_to_quantiles
# signatures
export known_residuals, oneway_icc, cluster_icc, residual_correlation,
       residual_eigen, concavity, heaping_profile, position_effects,
       overdispersion, signature_statistics, fit_null_model, null_signatures,
       interviewer_decomposition
# provenance
export provenance, write_results, git_commit

end
