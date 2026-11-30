# Latent-space NSUM simulator.
#
# Each respondent i has a latent social position z_i ∈ ℝ². Each hidden
# population k has a latent centre μ_k ∈ ℝ². The probability that any
# particular tie of respondent i lands in population k decays with the
# Euclidean distance ‖z_i − μ_k‖, producing clustered acquaintanceship:
# respondents close to μ_k tend to know disproportionately many members
# of population k, and populations whose centres are close induce
# positive cross-population dependence.
#
# Why this is intractable for likelihood-based MCMC:
#   - The marginal likelihood integrates over 2n + 2K_hidden latent
#     coordinates (≈ 1000+ for a 500-respondent survey).
#   - The joint posterior over {z_i, μ_k} has a rotation/reflection
#     invariance — rotating all coordinates by any angle leaves the
#     likelihood unchanged — so the posterior is multimodal with O(∞)
#     equivalent modes that HMC cannot traverse.
#   - Only the population-level estimand θ = (μ_d, σ_d, p_1, …, p_K)
#     is scientifically interesting; the latent positions are nuisance.
#
# The simulator below samples everything forward from the prior and
# returns raw counts. Known populations are assumed socially diffuse —
# no latent-centre dependence — so degree anchoring behaves as in the
# standard NSUM model.
#
# Requires nsum_functions.jl (for prepare_nsum_input).

using Distributions, Random, LinearAlgebra

"""
    latent_activations(z, μ, τ)

Compute the n × K_hidden matrix of (unnormalised) activations

    W[i, k] = exp(-‖z[i, :] − μ[k, :]‖² / (2 τ²))

and normalise each column so that `mean_i W[i, k] = 1`. This empirical
normalisation ensures the realised marginal prevalence of population k
across the sampled respondents matches the target `p_k` on average,
so the estimand is unchanged by the latent structure.
"""
function latent_activations(z::AbstractMatrix, μ::AbstractMatrix, τ::Real)
    n = size(z, 1)
    K = size(μ, 1)
    W = zeros(n, K)
    inv2τ2 = 1 / (2 * τ^2)
    for k in 1:K
        for i in 1:n
            r2 = (z[i, 1] - μ[k, 1])^2 + (z[i, 2] - μ[k, 2])^2
            W[i, k] = exp(-r2 * inv2τ2)
        end
        m = mean(view(W, :, k))
        m > 0 || error("zero activation column — τ too small?")
        W[:, k] ./= m
    end
    return W
end

"""
    simulate_nsum_latent(params, n; known_prevalences, τ_dist, σ_μ_dist, rng)

Simulate NSUM data under a latent-space model.

# Arguments
- `params`: [μ_d, σ_d, p_1, …, p_K_hidden]
- `n::Int`: number of respondents

# Keyword arguments
- `known_prevalences`: prevalences of the K_known anchoring populations
  (assumed diffuse in latent space, so their counts behave as in
  standard NSUM — they anchor the degree distribution)
- `τ_dist = Uniform(0.3, 2.0)`: prior on the bandwidth of the distance
  kernel. Small τ → sharp clustering; large τ → near-global mixing.
- `σ_μ_dist = Uniform(0.5, 2.0)`: prior on the standard deviation of the
  population centres around the origin (controls how spread-out the
  hidden populations are in latent space).
- `rng`: RNG for reproducibility.

# Returns
`(counts, degrees, z, μ, nuisance)` where `counts` is `n × K_total`,
`z` is the `n × 2` matrix of respondent positions, `μ` is the
`K_hidden × 2` matrix of population centres, and `nuisance` contains
the sampled `(τ, σ_μ)`.
"""
function simulate_nsum_latent(
    params::AbstractVector,
    n::Int;
    known_prevalences::AbstractVector,
    τ_dist = Uniform(0.3, 2.0),
    σ_μ_dist = Uniform(0.5, 2.0),
    rng::AbstractRNG = Random.default_rng(),
)
    μ_d = Float64(params[1])
    σ_d = Float64(params[2])
    p_hidden = Float64.(params[3:end])

    K_known  = length(known_prevalences)
    K_hidden = length(p_hidden)
    K_total  = K_known + K_hidden

    τ   = rand(rng, τ_dist)
    σ_μ = rand(rng, σ_μ_dist)

    z = randn(rng, n, 2)                      # respondent positions
    μ = σ_μ .* randn(rng, K_hidden, 2)        # population centres

    W = latent_activations(z, μ, τ)           # n × K_hidden, column-normalised

    degrees     = rand(rng, LogNormal(μ_d, σ_d), n)
    degrees_int = max.(1, round.(Int, degrees))

    # Poisson counts: y_ik ~ Poisson(d_i · p_k · W[i,k]) for hidden pops,
    # and y_ik ~ Poisson(d_i · known_prev[k]) for known pops. Poisson
    # avoids the 0 ≤ p ≤ 1 clamp that would otherwise truncate large
    # activations near a population centre and under-shoot the marginal
    # prevalence. Since E_i W[i,k] = 1 by construction, the realised
    # marginal rate across respondents matches the target p_k.
    counts = zeros(Int, n, K_total)
    for i in 1:n
        d_i = degrees_int[i]
        for k in 1:K_known
            λ = d_i * Float64(known_prevalences[k])
            counts[i, k] = rand(rng, Poisson(max(λ, 1e-12)))
        end
        for k in 1:K_hidden
            λ = d_i * p_hidden[k] * W[i, k]
            counts[i, K_known + k] = rand(rng, Poisson(max(λ, 1e-12)))
        end
    end

    nuisance = (; τ, σ_μ)
    return counts, degrees_int, z, μ, nuisance
end

"""
    nsum_simulator_latent(n, known_prevalences; kwargs...)

NBE/NPE-training simulator under the latent-space NSUM data-generating
process. Outputs `log(count + 1)` for all populations (known and
hidden) concatenated with the known-prevalence anchors. Drop-in for
`train(estimator, sampler, simulator, …)`.

`kwargs` are forwarded to `simulate_nsum_latent` (e.g. `τ_dist`,
`σ_μ_dist`).
"""
function nsum_simulator_latent(
    n::Int,
    known_prevalences::AbstractVector;
    kwargs...,
)
    K_known = length(known_prevalences)

    return function(θ_batch, m)
        batch_size = size(θ_batch, 2)
        K_hidden   = size(θ_batch, 1) - 2
        K_total    = K_known + K_hidden
        n_features = K_total + K_known

        output = zeros(Float32, n_features, n, batch_size)
        for m_idx in 1:batch_size
            params = θ_batch[:, m_idx]
            counts, _, _, _, _ = simulate_nsum_latent(
                params, n;
                known_prevalences = known_prevalences,
                kwargs...,
            )
            Y = log.(Float32.(counts) .+ 1f0)
            Y_prepared = prepare_nsum_input(Y, known_prevalences)
            output[:, :, m_idx] = Y_prepared'
        end
        return output
    end
end
