# Recall-subset NSUM simulator.
#
# Cognitive model: when asked "how many X do you know?", a respondent does
# not enumerate all d_i alters — they retrieve a random subset of size
# q_i · d_i and count within it. Under this process:
#
#   - True contacts for respondent i with population k: λ_ik^* = d_i · p_k
#   - Recall fraction q_i ∈ (0, 1), shared across populations for respondent i
#   - Observed count: y_ik ~ Poisson(d_i · p_k · q_i)
#
# The same q_i multiplies all populations for a given respondent, so a
# "forgetful" respondent under-reports every population simultaneously.
# This induces positive cross-population dependence within-respondent that
# the standard conditional-independence Poisson likelihood cannot express
# — it predicts variance equal to the mean and zero within-respondent
# covariance, while recall thinning produces over-dispersion and positive
# covariance proportional to Var(q_i).
#
# Marginal estimand preservation: E[y_ik] = E[d_i] · E[q_i] · p_k. Known-
# population anchors are thinned by the same q_i, so the ratio (hidden
# count) / (known count) is unbiased for p_k / known_p_k, and the naive
# NSUM estimand is unchanged on average. The latent q_i is nuisance that
# the estimator must absorb, just like τ in the latent-space model and
# (π, ρ, ω) in the SBM model.
#
# Why this is intractable for likelihood-based MCMC:
#   - The marginal likelihood integrates over n latent recall fractions
#     q_1, …, q_n (500-dim for our setup) plus the two Beta hyperparameters.
#   - Each q_i is weakly identified — one respondent's counts give only
#     a noisy signal about their own q_i — so HMC samples wander the n-dim
#     latent space inefficiently.
#   - Only θ = (μ_d, σ_d, p_1, …, p_K) is scientifically interesting.
#
# Requires nsum_functions.jl (for prepare_nsum_input).

using Distributions, Random

"""
    simulate_nsum_recall(params, n; known_prevalences, m_q_dist, κ_q_dist, rng)

Simulate NSUM data under a recall-subset model.

# Arguments
- `params`: [μ_d, σ_d, p_1, …, p_K_hidden]
- `n::Int`: number of respondents

# Keyword arguments
- `known_prevalences`: prevalences of the K_known anchoring populations.
  Known-population counts are thinned by the *same* q_i as hidden-
  population counts, preserving the ratio used for degree anchoring.
- `m_q_dist = Uniform(0.3, 0.9)`: prior on the mean recall fraction.
  Small values → respondents recall only a fraction of their alters;
  values near 1 → near-full recall.
- `κ_q_dist = Uniform(2.0, 50.0)`: prior on the Beta concentration. Low
  concentration → heterogeneous recall across respondents (high Var(q_i),
  strong within-respondent dependence); high concentration → near-uniform
  q_i and near-independent counts.
- `rng`: RNG for reproducibility.

# Returns
`(counts, degrees, q, nuisance)` where `counts` is `n × K_total`, `q` is
the `n`-vector of recall fractions, and `nuisance` contains `(m_q, κ_q)`.
"""
function simulate_nsum_recall(
    params::AbstractVector,
    n::Int;
    known_prevalences::AbstractVector,
    m_q_dist = Uniform(0.3, 0.9),
    κ_q_dist = Uniform(2.0, 50.0),
    rng::AbstractRNG = Random.default_rng(),
)
    μ_d = Float64(params[1])
    σ_d = Float64(params[2])
    p_hidden = Float64.(params[3:end])

    K_known  = length(known_prevalences)
    K_hidden = length(p_hidden)
    K_total  = K_known + K_hidden

    m_q = rand(rng, m_q_dist)
    κ_q = rand(rng, κ_q_dist)
    α_q = m_q * κ_q
    β_q = (1 - m_q) * κ_q

    q = rand(rng, Beta(α_q, β_q), n)           # per-respondent recall fraction

    degrees     = rand(rng, LogNormal(μ_d, σ_d), n)
    degrees_int = max.(1, round.(Int, degrees))

    counts = zeros(Int, n, K_total)
    for i in 1:n
        d_i = degrees_int[i]
        q_i = q[i]
        for k in 1:K_known
            λ = d_i * Float64(known_prevalences[k]) * q_i
            counts[i, k] = rand(rng, Poisson(max(λ, 1e-12)))
        end
        for k in 1:K_hidden
            λ = d_i * p_hidden[k] * q_i
            counts[i, K_known + k] = rand(rng, Poisson(max(λ, 1e-12)))
        end
    end

    nuisance = (; m_q, κ_q)
    return counts, degrees_int, q, nuisance
end

"""
    nsum_simulator_recall(n, known_prevalences; kwargs...)

NBE/NPE-training simulator under the recall-subset data-generating
process. Drop-in for `train(estimator, sampler, simulator, …)`.

`kwargs` are forwarded to `simulate_nsum_recall` (e.g. `m_q_dist`,
`κ_q_dist`).
"""
function nsum_simulator_recall(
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
            counts, _, _, _ = simulate_nsum_recall(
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
