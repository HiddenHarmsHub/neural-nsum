# HMC baseline: conditionally independent **Poisson** NSUM, fitted with NUTS in Turing.
#
# Ported from legacy/mcmc_binomial_independent.jl. Changes:
# - Fast: sufficient statistics and reverse-mode AD (see the model below).
# - Named for what it is. The likelihood is y_ik ~ Poisson(d_i p_k), with d_i
#   continuous. The legacy code and the paper called it "Binomial-independent".
#   The matching well-specified simulator is `StandardNSUM(count = :poisson)`.
# - The priors are built from an `NSUMPrior`, so they always match the
#   estimator. Hidden prevalences are sampled on the scale the prior is stated
#   on and reported as natural-log p, the package convention.
# - Results are returned as draws of θ = [μ_d, σ_d, log p…] (d × N). Coverage
#   then goes through the same `draws_to_quantiles` + `coverage_summary` path
#   as the neural estimators, at every level, not only 95%.
#
# Usage: include this file after `using NeuralNSUM`. Turing is heavy, so it is
# kept out of the package module.

using Turing, MCMCChains, Random, DataFrames
using ReverseDiff
using NeuralNSUM: NSUMPrior, PrevalencePrior, ARDData, known_block, hidden_block

# The likelihood is written through its sufficient statistics. With
# λ_ik = d_i p_k, the Poisson log-likelihood is
#   Σ_ik [y_ik log λ_ik − λ_ik − log y_ik!]
#     = Σ_i r_i log d_i + Σ_k c_k log p_k − (Σ_k p_k) Σ_i d_i + const,
# where r_i are row totals and c_k column totals. The posterior is identical to
# the per-cell version, but each gradient costs O(n + K) rather than O(nK).
# Reverse-mode AD (ReverseDiff with a compiled tape) keeps the cost flat in the
# n respondent latents; Turing's ForwardDiff default scales with n and was far
# too slow at n = 500.
@model function poisson_independent_nsum(r, c_known, c_hidden, p_known, n, μ_prior, σ_prior, p_priors, p_scales)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)                 # on each prior's own scale
    logp = [s === :p ? log(x[k]) : s === :log10p ? x[k] * log(10) : x[k] for (k, s) in enumerate(p_scales)]
    z ~ filldist(Normal(), n)               # non-centred log-degree
    log_d = μ_d .+ σ_d .* z
    P = sum(p_known) + sum(exp.(logp))
    Turing.@addlogprob! sum(r .* log_d) + sum(c_hidden .* logp) - P * sum(exp.(log_d)) +
                        sum(c_known .* log.(p_known))
    return logp
end

"""
    fit_hmc_standard(data, prior; n_warmup = 1000, n_samples = 1000, n_chains = 4,
                     target_accept = 0.8, rng)

Returns `(draws, chain, seconds)`. `draws` is a d × (n_samples·n_chains)
matrix of θ = [μ_d, σ_d, log p_1, …].
"""
function fit_hmc_standard(data::ARDData, prior::NSUMPrior; n_warmup::Int = 1000,
                          n_samples::Int = 1000, n_chains::Int = 4,
                          target_accept::Float64 = 0.8, rng = Random.default_rng())
    Kh = length(prior.p)
    Y = data.Y
    Kk = length(data.design.p_known)
    r = Float64.(vec(sum(Y; dims = 2)))
    c = Float64.(vec(sum(Y; dims = 1)))
    model = poisson_independent_nsum(r, c[1:Kk], c[(Kk + 1):end], data.design.p_known, size(Y, 1),
                                     prior.μ_d, prior.σ_d,
                                     [pp.dist for pp in prior.p], [pp.scale for pp in prior.p])
    sampler = NUTS(n_warmup, target_accept; adtype = AutoReverseDiff(; compile = true))
    t = @elapsed chain = sample(rng, model, sampler, MCMCThreads(), n_samples, n_chains;
                                progress = false, chain_type = MCMCChains.Chains)
    μ = vec(Array(chain[:μ_d])); σ = vec(Array(chain[:σ_d]))
    logp = map(1:Kh) do k
        x = vec(Array(chain[Symbol("x[$k]")]))
        s = prior.p[k].scale
        s === :p ? log.(x) : s === :log10p ? x .* log(10) : x
    end
    draws = permutedims(hcat(μ, σ, logp...))
    draws, chain, t
end

"""
    hmc_diagnostics_ok(chain, Kh; rhat = 1.01, ess = 400) -> (ok, rhat_max, ess_min)

R̂ and ESS checked on the global parameters only.
"""
function hmc_diagnostics_ok(chain, Kh::Int; rhat::Float64 = 1.01, ess::Float64 = 400.0)
    syms = vcat([:μ_d, :σ_d], [Symbol("x[$k]") for k in 1:Kh])
    st = summarystats(chain[:, syms, :])
    df = DataFrame(st)
    rmax = maximum(df.rhat); emin = minimum(df.ess_bulk)
    (rmax < rhat && emin > ess, rmax, emin)
end
