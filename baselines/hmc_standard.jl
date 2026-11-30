# HMC baseline: conditionally independent **Poisson** NSUM, fitted with NUTS in Turing.
#
# Ported from legacy/mcmc_binomial_independent.jl. Changes:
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
using NeuralNSUM: NSUMPrior, PrevalencePrior, ARDData, known_block, hidden_block

@model function poisson_independent_nsum(Y, p_known, Kh, μ_prior, σ_prior, p_priors, p_scales)
    n, Kk = size(Y, 1), length(p_known)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)                 # on each prior's own scale
    logp = [s === :p ? log(x[k]) : s === :log10p ? x[k] * log(10) : x[k] for (k, s) in enumerate(p_scales)]
    z ~ filldist(Normal(), n)               # non-centred log-degree
    log_d = μ_d .+ σ_d .* z
    for i in 1:n
        for k in 1:Kk
            Y[i, k] ~ Poisson(exp(log_d[i]) * p_known[k])
        end
        for k in 1:Kh
            Y[i, Kk + k] ~ Poisson(exp(log_d[i] + logp[k]))
        end
    end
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
    model = poisson_independent_nsum(data.Y, data.design.p_known, Kh, prior.μ_d, prior.σ_d,
                                     [pp.dist for pp in prior.p], [pp.scale for pp in prior.p])
    t = @elapsed chain = sample(rng, model, NUTS(n_warmup, target_accept), MCMCThreads(),
                                n_samples, n_chains; progress = false,
                                chain_type = MCMCChains.Chains)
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
