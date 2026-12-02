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
# Usage: include baselines/baselines.jl (which includes this file) after `using NeuralNSUM`.
# Turing is heavy, so it is kept out of the package module.

# The likelihood is written through its sufficient statistics. With
# λ_ik = d_i p_k, the Poisson log-likelihood is
#   Σ_ik [y_ik log λ_ik − λ_ik − log y_ik!]
#     = Σ_i r_i log d_i + Σ_k c_k log p_k − (Σ_k p_k) Σ_i d_i + const,
# where r_i are row totals and c_k column totals. The posterior is identical to
# the per-cell version, but each gradient costs O(n + K) rather than O(nK).
# Reverse-mode AD (ReverseDiff with a compiled tape) keeps the cost flat in the
# n respondent latents; Turing's ForwardDiff default scales with n and was far
# too slow at n = 500.
@model function poisson_independent_nsum(r, c_known, c_hidden, p_known, n, μ_prior, σ_prior, p_priors, p_scales,
                                          centred = true)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)                 # on each prior's own scale
    logp = _logp(x, p_scales)
    # Log-degrees, centred by default. When each log d_i is pinned down by its own row total r_i
    # (about 20 known items) and σ_d is not small, the non-centred form couples all n z_i to
    # (μ_d, σ_d): 31% of the pc_standard_sub500 fits missed R̂ < 1.01 / ESS > 400, rising with σ_d.
    # Centred, 96% converge; the rest have small σ_d or weak data, where the centred form has a
    # funnel and the non-centred one mixes well (results/hmc_convergence/). So scripts/12_hmc.jl
    # refits a failed centred fit non-centred. Both forms are the same posterior.
    if centred
        log_d ~ filldist(Normal(μ_d, σ_d), n)
    else
        z ~ filldist(Normal(), n)
        log_d = μ_d .+ σ_d .* z
    end
    P = sum(p_known) + sum(exp.(logp))
    Turing.@addlogprob! sum(r .* log_d) + sum(c_hidden .* logp) - P * sum(exp.(log_d)) +
                        sum(c_known .* log.(p_known))
    return logp
end

"""
    fit_hmc_standard(data, prior; n_warmup = 1000, n_samples = 1000, n_chains = 4, centred = true,
                     target_accept = 0.8, rng)

Returns `(draws, chain, seconds)`. `draws` is a d × (n_samples·n_chains)
matrix of θ = [μ_d, σ_d, log p_1, …].
"""
function fit_hmc_standard(data::ARDData, prior::NSUMPrior; n_warmup::Int = 1000,
                          n_samples::Int = 1000, n_chains::Int = 4,
                          target_accept::Float64 = 0.8, rng = Random.default_rng(), centred::Bool = true)
    Y = data.Y
    Kk = length(data.design.p_known)
    r = Float64.(vec(sum(Y; dims = 2)))
    c = Float64.(vec(sum(Y; dims = 1)))
    model = poisson_independent_nsum(r, c[1:Kk], c[(Kk + 1):end], data.design.p_known, size(Y, 1),
                                     prior.μ_d, prior.σ_d,
                                     [pp.dist for pp in prior.p], [pp.scale for pp in prior.p], centred)
    chain, t = run_nuts(model; n_warmup, n_samples, n_chains, target_accept, rng, compile = true)
    draws = theta_draws(chain, prior)
    draws, chain, t
end
