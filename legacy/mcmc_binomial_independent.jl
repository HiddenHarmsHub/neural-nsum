# Binomial-independent NSUM model for the MCMC–NPE comparison study.
#
# We fit this model with HMC to data simulated under one of the three
# intractable DGPs (SBM, latent-space, recall-subset). The point of the
# comparison is that the Binomial-independent likelihood ignores cross-
# population dependence, so its posterior is miscalibrated when the truth
# has such dependence. The NPE, trained on simulations from the true DGP,
# is not.
#
# Likelihood specification (Maltiel–Salganik, 2015):
#   log d_i       ~ Normal(μ_d, σ_d)          per respondent
#   y_{ik} | d_i  ~ Binomial(d_i, p_k)        independent across k
#
# HMC requires continuous latents, so we use the Poisson approximation
#   y_{ik} | d_i  ~ Poisson(d_i · p_k)
# which is standard in the NSUM literature and, at typical degree (~300)
# and prevalence (~0.02), agrees with the Binomial to three decimal places
# in the likelihood.
#
# Priors match the training priors of the three NPEs exactly. Hidden-group
# prevalences use group-specific priors (see `DEFAULT_HIDDEN_PRIORS` in
# nsum_functions.jl) because exchangeable priors cause permutation
# non-identifiability on the labelled p_k outputs.
#   μ_d  ~ Uniform(5.0, 6.5)
#   σ_d  ~ Uniform(0.3, 1.0)
#   p_k  ~ hidden_p_priors[k]    # one Beta per hidden group

using Turing, MCMCChains, Random, Statistics, DataFrames

@model function nsum_binomial_independent(
    Y,
    known_prevalences,
    hidden_p_priors,
)
    n        = size(Y, 1)
    K_total  = size(Y, 2)
    K_known  = length(known_prevalences)
    K_hidden = K_total - K_known

    length(hidden_p_priors) == K_hidden || error(
        "hidden_p_priors length ($(length(hidden_p_priors))) must equal K_hidden ($K_hidden)"
    )

    μ_d ~ Uniform(5.0, 6.5)
    σ_d ~ Uniform(0.3, 1.0)

    p = Vector{Float64}(undef, K_hidden)
    for k in 1:K_hidden
        p[k] ~ hidden_p_priors[k]
    end

    log_d = Vector{Float64}(undef, n)
    for i in 1:n
        log_d[i] ~ Normal(μ_d, σ_d)
    end

    for i in 1:n
        λ_base = exp(log_d[i])
        for k in 1:K_known
            λ_ik = max(λ_base * known_prevalences[k], 1e-12)
            Y[i, k] ~ Poisson(λ_ik)
        end
        for k in 1:K_hidden
            λ_ik = max(λ_base * p[k], 1e-12)
            Y[i, K_known + k] ~ Poisson(λ_ik)
        end
    end
end

"""
    run_binomial_mcmc(Y, known_prevalences;
                      n_warmup, n_samples, n_chains, target_accept)

Run NUTS on the Binomial-independent NSUM model. `Y` is the (n × K_total)
matrix of raw integer counts with known populations in the first
`length(known_prevalences)` columns.

Returns `(chain, elapsed_seconds)`.
"""
function run_binomial_mcmc(
    Y::Matrix{Int},
    known_prevalences::AbstractVector;
    hidden_p_priors = DEFAULT_HIDDEN_PRIORS,
    n_warmup::Int          = 1000,
    n_samples::Int         = 1000,
    n_chains::Int          = 4,
    target_accept::Float64 = 0.8,
)
    kp    = Float64.(known_prevalences)
    model = nsum_binomial_independent(Y, kp, hidden_p_priors)

    t = @elapsed begin
        chain = sample(
            model,
            NUTS(n_warmup, target_accept),
            MCMCThreads(),
            n_samples,
            n_chains;
            progress = false,
        )
    end

    return chain, t
end

"""
    global_param_symbols(K_hidden) -> Vector{Symbol}

Turing symbols for the five (or K_hidden+2) global parameters whose
coverage we report. Ordered to match the NPE's parameter vector:
(μ_d, σ_d, p_1, …, p_{K_hidden}).
"""
function global_param_symbols(K_hidden::Int)
    return vcat([:μ_d, :σ_d], [Symbol("p[$k]") for k in 1:K_hidden])
end

"""
    diagnostics_ok(chain, K_hidden; rhat_threshold = 1.01, ess_threshold = 400)
        -> (ok::Bool, rhat_max::Float64, ess_min::Float64)

Check HMC diagnostics on the global parameters only (d_i nuisance latents
are excluded, as with any high-dimensional hierarchical model they can
inflate R̂ without being the estimand).
"""
function diagnostics_ok(
    chain::Chains,
    K_hidden::Int;
    rhat_threshold::Float64 = 1.01,
    ess_threshold::Float64  = 400.0,
)
    syms = global_param_symbols(K_hidden)
    rhat_vals = Float64[]
    ess_vals  = Float64[]
    for s in syms
        try
            r  = MCMCChains.rhat(chain[:, [s], :])
            e  = MCMCChains.ess(chain[:, [s], :])
            push!(rhat_vals, Float64(DataFrame(r).rhat[1]))
            push!(ess_vals,  Float64(DataFrame(e).ess[1]))
        catch err
            @warn "Diagnostics failed for $s: $err"
            return (false, NaN, NaN)
        end
    end
    rhat_max = maximum(rhat_vals)
    ess_min  = minimum(ess_vals)
    ok = isfinite(rhat_max) && isfinite(ess_min) &&
         rhat_max < rhat_threshold && ess_min > ess_threshold
    return (ok, rhat_max, ess_min)
end

"""
    central_coverage_indicators(samples, θ_true) -> NamedTuple

Given a vector of posterior draws for a scalar parameter and its true
value, return 0/1 indicators for whether θ_true falls inside the central
50 %, 80 %, and 95 % credible intervals.
"""
function central_coverage_indicators(samples::AbstractVector, θ_true::Real)
    q025 = quantile(samples, 0.025)
    q10  = quantile(samples, 0.10)
    q25  = quantile(samples, 0.25)
    q75  = quantile(samples, 0.75)
    q90  = quantile(samples, 0.90)
    q975 = quantile(samples, 0.975)
    return (
        in50 = Int(q25  <= θ_true <= q75),
        in80 = Int(q10  <= θ_true <= q90),
        in95 = Int(q025 <= θ_true <= q975),
    )
end

"""
    extract_mcmc_param_samples(chain, K_hidden) -> Matrix{Float64}

Return a (n_params × n_draws) matrix of posterior draws for the five
global parameters, pooled across chains. Row order matches the NPE's
parameter vector.
"""
function extract_mcmc_param_samples(chain::Chains, K_hidden::Int)
    syms = global_param_symbols(K_hidden)
    rows = Vector{Vector{Float64}}(undef, length(syms))
    for (j, s) in enumerate(syms)
        rows[j] = Float64.(vec(Array(chain[:, s, :])))
    end
    return hcat(rows...)'   # (n_params × n_draws)
end
