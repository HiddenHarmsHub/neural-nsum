# Likelihood-based baselines, fitted with NUTS (Turing). Include this file after
# `using NeuralNSUM`; Turing is heavy, so it stays out of the package module.
#
# Methods (`fit_baseline(method, data, prior, model; kwargs...)`):
#   "standard_poisson"  exact posterior under StandardNSUM(count = :poisson) — gold standard for the
#                       standard positive control, and the naive baseline everywhere else
#   "sbm_poisson"       exact posterior under SBMNSUM(count = :poisson), blocks summed out — gold
#                       standard for the SBM positive control
#   "cluster_re"        cluster random-effects NSUM — tractable competitor to ClusteredNSUM
#   "concave_heap"      concave reporting curve + heaping as interval censoring — tractable
#                       competitor to SeqRecallNSUM
#   "zheng_od"          Zheng, Salganik & Gelman (2006) overdispersed NSUM — published competitor
#   "laga_corr"         Laga, Bao & Niu (2023) correlated NSUM — published competitor
#   "seqrecall_exact"   exact posterior under SeqRecallNSUM (Gibbs: FFBS + NUTS) — gold standard for
#                       the SeqRecall positive control
# Each returns (draws::d × N, chain, seconds), with θ = [μ_d, σ_d, log p_k].

using Distributions: SpecialFunctions
using .SpecialFunctions: loggamma, digamma

include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "hmc_standard.jl"))
include(joinpath(@__DIR__, "hmc_sbm.jl"))
include(joinpath(@__DIR__, "tractable.jl"))
include(joinpath(@__DIR__, "published.jl"))
include(joinpath(@__DIR__, "seqrecall_exact.jl"))
include(joinpath(@__DIR__, "seqrecall_gibbs.jl"))

const BASELINES = Dict{String, Function}(
    "standard_poisson" => (data, prior, model; kw...) -> fit_hmc_standard(data, prior; kw...),
    "sbm_poisson" => fit_hmc_sbm,
    "cluster_re" => fit_cluster_re,
    "concave_heap" => fit_concave_heap,
    "zheng_od" => fit_zheng_od,
    "laga_corr" => fit_laga_corr,
    "seqrecall_exact" => fit_seqrecall_exact,
)

"""
    fit_baseline(method, data, prior, model; n_warmup, n_samples, n_chains, target_accept, rng)
"""
function fit_baseline(method::AbstractString, data, prior, model; kw...)
    haskey(BASELINES, method) || error("unknown baseline $method; available: $(join(sort(collect(keys(BASELINES))), ", "))")
    BASELINES[method](data, prior, model; kw...)
end

"""
    gold_method(model) -> String or nothing

The baseline that is the exact posterior for `model`, if there is one.
"""
gold_method(model) =
    model isa StandardNSUM && model.count === :poisson ? "standard_poisson" :
    model isa SBMNSUM && model.count === :poisson ? "sbm_poisson" :
    model isa SeqRecallNSUM ? "seqrecall_exact" : nothing
