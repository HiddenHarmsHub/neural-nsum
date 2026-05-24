# Stochastic Block Model NSUM simulator.
#
# Respondents belong to latent blocks. Within-block ties are ρ-times more
# likely than between-block ties. Hidden populations have block-specific
# concentrations (homophily), so being in one block predicts exposure to
# multiple populations at once — inducing dependence across populations
# that the standard Poisson-independent NSUM likelihood cannot express.
#
# Nuisance parameters (π, ρ, ω) are sampled per-dataset and marginalized
# by the NBE during training. Known populations are assumed uniformly
# distributed across blocks, so degree anchoring behaves identically to
# the standard NSUM model.
#
# Requires nsum_functions.jl (for prepare_nsum_input).

using Distributions, Random

"""
    build_mixing_matrix(π, ρ)

Build the B × B mixing matrix M where `M[b, b']` is the fraction of a
respondent-in-block-b's ties that are with block b'.

Under an SBM with within-block edge rate ρ·c and between-block rate c,
the expected fraction of a block-b node's ties that go to block b' is:

    M[b, b'] ∝ π[b'] · (ρ if b == b', else 1)

with rows normalized to sum to 1. `ρ = 1` → global mixing (M[b, b'] = π[b']),
`ρ → ∞` → block isolation (M[b, b] → 1).
"""
function build_mixing_matrix(π::AbstractVector, ρ::Real)
    B = length(π)
    M = zeros(B, B)
    for b in 1:B
        denom = ρ * π[b] + (1 - π[b])
        for b_prime in 1:B
            w = (b == b_prime ? ρ : 1.0) * π[b_prime]
            M[b, b_prime] = w / denom
        end
    end
    return M
end

"""
    block_prevalences(p_hidden, π, ω)

Compute a B × K_hidden matrix `φ` of block-specific prevalences:

    φ[b, k] = p_hidden[k] · ω[b, k] / π[b]    (clamped to [0, 1])

Because each column of ω sums to 1 (Dirichlet), the unclamped construction
satisfies Σ_b π[b] · φ[b, k] = p_hidden[k], preserving the prior marginal
prevalence. Clamping kicks in only when a small block is heavily loaded for
a population and causes a mild marginal shift we treat as simulator noise.
"""
function block_prevalences(
    p_hidden::AbstractVector,
    π::AbstractVector,
    ω::AbstractMatrix,
)
    B, K = size(ω)
    φ = zeros(B, K)
    for k in 1:K, b in 1:B
        φ[b, k] = min(Float64(p_hidden[k]) * ω[b, k] / π[b], 1.0)
    end
    return φ
end

"""
    simulate_nsum_sbm_unbinned(params, n; known_prevalences, B, ρ_dist,
                                π_conc, ω_conc, rng)

Simulate NSUM data under a stochastic block model.

# Arguments
- `params`: [μ_d, σ_d, p_1, …, p_K_hidden] (same as standard simulator)
- `n::Int`: number of respondents

# Keyword Arguments
- `known_prevalences`: prevalences of the K_known anchoring populations
  (assumed uniformly distributed across blocks)
- `B::Int = 5`: number of latent blocks
- `ρ_dist = Uniform(1.0, 20.0)`: prior on the within/between edge rate ratio
- `π_conc = 2.0`: Dirichlet concentration for block-size proportions π
  (higher → more uniform blocks)
- `ω_conc = 0.5`: Dirichlet concentration for per-population across-block
  weights ω (lower → more concentrated / stronger homophily)
- `rng`: RNG for reproducibility

# Returns
`(counts, degrees, blocks, nuisance)` where `counts` is `n × K_total`,
`blocks[i] ∈ 1:B`, and `nuisance` contains `(π, ρ, ω, M, φ)`.
"""
function simulate_nsum_sbm_unbinned(
    params::AbstractVector,
    n::Int;
    known_prevalences::AbstractVector,
    B::Int = 5,
    ρ_dist = Uniform(1.0, 20.0),
    π_conc::Float64 = 2.0,
    ω_conc::Float64 = 0.5,
    rng::AbstractRNG = Random.default_rng(),
)
    μ_d = Float64(params[1])
    σ_d = Float64(params[2])
    p_hidden = Float64.(params[3:end])

    K_known  = length(known_prevalences)
    K_hidden = length(p_hidden)
    K_total  = K_known + K_hidden

    π = rand(rng, Dirichlet(fill(π_conc, B)))
    ρ = rand(rng, ρ_dist)
    ω = hcat([rand(rng, Dirichlet(fill(ω_conc, B))) for _ in 1:K_hidden]...)

    M = build_mixing_matrix(π, ρ)
    φ = block_prevalences(p_hidden, π, ω)
    p_eff_hidden = M * φ                     # B × K_hidden

    blocks      = rand(rng, Distributions.Categorical(π), n)
    degrees     = rand(rng, LogNormal(μ_d, σ_d), n)
    degrees_int = max.(1, round.(Int, degrees))

    counts = zeros(Int, n, K_total)
    for i in 1:n
        d_i = degrees_int[i]
        b_i = blocks[i]
        for k in 1:K_known
            counts[i, k] = rand(rng, Binomial(d_i, Float64(known_prevalences[k])))
        end
        for k in 1:K_hidden
            p_ik = clamp(p_eff_hidden[b_i, k], 0.0, 1.0)
            counts[i, K_known + k] = rand(rng, Binomial(d_i, p_ik))
        end
    end

    nuisance = (; π, ρ, ω, M, φ)
    return counts, degrees_int, blocks, nuisance
end

"""
    nsum_simulator_sbm(n, known_prevalences; kwargs...)

NBE-training simulator using the SBM-NSUM data-generating process. Outputs
`log(count + 1)` for all populations (known and hidden) concatenated with
the known-prevalence anchors. Drop-in for `train(estimator, sampler, simulator, …)`.

`kwargs` are forwarded to `simulate_nsum_sbm_unbinned` (e.g. `B`, `ρ_dist`,
`π_conc`, `ω_conc`) so the caller controls the nuisance prior.
"""
function nsum_simulator_sbm(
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
            counts, _, _, _ = simulate_nsum_sbm_unbinned(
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
