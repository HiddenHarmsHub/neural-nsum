# HMC gold standard for the Poisson SBM NSUM (`SBMNSUM(count = :poisson)`).
#
# The SBM marginal is a finite mixture over each respondent's block, so it can
# be fitted exactly once the blocks are summed out:
#   p(y_i | d_i, ·) = Σ_b π_b Π_k Poisson(y_ik; d_i p̃_bk),
#   p̃_bk = λ φ_bk + (1 − λ) p_k,   φ_bk = p_k ω_bk / π_b   (uncapped, as in the simulator)
# with log d_i = μ_d + σ_d z_i. The nuisance parameters are sampled with exactly
# the simulator's priors: π ~ Dir(π_conc), ω_·k ~ Dir(ω_conc) (hidden) or
# Dir(ω_known_conc) (known, if known_structure), and λ ~ λ_dist. Up to a
# constant,
#   log p(y_i | d_i, ·) = r_i log d_i + logsumexp_b [log π_b + Σ_k y_ik log p̃_bk − d_i Σ_k p̃_bk],
# which costs O(n·B·K) per gradient.
#
# Block labels are exchangeable, so chains may sit in different label
# permutations. θ is invariant to that, so diagnostics are checked on θ only.
# The logsumexp shift depends on the data values, so the ReverseDiff tape is
# not compiled.

@model function sbm_poisson_nsum(Y, r, p_known, n, B, μ_prior, σ_prior, p_priors, p_scales,
                                 π_conc, ω_conc, ω_known_conc, known_structure, λ_dist)
    Kk, Kh = length(p_known), length(p_priors)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    z ~ filldist(Normal(), n)
    π ~ Dirichlet(B, π_conc)
    ωh ~ filldist(Dirichlet(B, ω_conc), Kh)                       # B × Kh
    if known_structure
        ωk ~ filldist(Dirichlet(B, ω_known_conc), Kk)            # B × Kk
    else
        ωk = repeat(π, 1, Kk)                                      # φ_bk = p_k
    end
    λ ~ λ_dist
    p = vcat(p_known, exp.(logp_h))
    ω = hcat(ωk, ωh)
    p̃ = λ .* (p' .* ω ./ π) .+ (1 - λ) .* p'                       # B × K
    log_d = μ_d .+ σ_d .* z
    A = Y * log.(p̃)' .- exp.(log_d) * sum(p̃; dims = 2)' .+ log.(π)'   # n × B
    m = maximum(A; dims = 2)
    Turing.@addlogprob! sum(m .+ log.(sum(exp.(A .- m); dims = 2))) + sum(r .* log_d)
    return logp_h
end

"""
    fit_hmc_sbm(data, prior, model::SBMNSUM; n_warmup, n_samples, n_chains, target_accept, rng)
        -> (draws, chain, seconds)

The exact posterior of θ under `SBMNSUM(count = :poisson)`, with blocks summed out.
"""
function fit_hmc_sbm(data::ARDData, prior::NSUMPrior, model; n_warmup::Int = 1000, n_samples::Int = 1000,
                     n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng())
    model.count === :poisson || error("the SBM gold standard is exact only for SBMNSUM(count = :poisson)")
    Y = Float64.(data.Y)
    r = vec(sum(Y; dims = 2))
    pp, ps = _p_priors(prior)
    tm = sbm_poisson_nsum(Y, r, data.design.p_known, size(Y, 1), model.B, prior.μ_d, prior.σ_d, pp, ps,
                          model.π_conc, model.ω_conc, model.ω_known_conc, model.known_structure, model.λ_dist)
    chain, t = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = false)
    theta_draws(chain, prior), chain, t
end
