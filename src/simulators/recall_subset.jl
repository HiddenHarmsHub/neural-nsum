# Recall-subset NSUM (ported from legacy/recall_nsum.jl).
#
# Caveat for the paper
# --------------------
# Here d_i and q_i enter the model only through the product d̃_i = d_i q_i, for
# both the known and the hidden populations. Given d̃_i, the counts are
# conditionally independent, so this is standard Poisson NSUM with an
# "effective degree" whose log follows N(μ_d, σ_d²) ∗ log Beta. Consequences:
# - μ_d (the mean of the log *true* degree) is identified only through the
#   prior on (m_q, κ_q).
# - The legacy HMC coverage of 0.010 on μ_d compares different estimands; it
#   does not measure a cost of conditional independence.
# The revision keeps this model as a rung on the response ladder, nested
# inside the sequential enumerate-or-estimate model, and labels it as a
# degree-misspecification case.

"""
    RecallSubsetNSUM(; mq_dist = Uniform(0.3, 0.9), κq_dist = Uniform(2, 50))

Draws q_i ~ Beta(m_q κ_q, (1 − m_q) κ_q), then y_ik ~ Poisson(d_i p_k q_i),
with d_i continuous.
"""
Base.@kwdef struct RecallSubsetNSUM <: ARDModel
    mq_dist::UnivariateDistribution = Uniform(0.3, 0.9)
    κq_dist::UnivariateDistribution = Uniform(2.0, 50.0)
end
model_name(::RecallSubsetNSUM) = "recall_subset"

function sample_nuisance(m::RecallSubsetNSUM, design::ARDDesign, rng::AbstractRNG)
    mq = rand(rng, m.mq_dist); κq = rand(rng, m.κq_dist)
    (; mq, κq, q = rand(rng, Beta(mq * κq, (1 - mq) * κq), design.n))
end

function simulate_full(m::RecallSubsetNSUM, θ::AbstractVector, η::NamedTuple,
                       design::ARDDesign, rng::AbstractRNG; Y::Union{Nothing, Matrix{Int}} = nothing)
    μd, σd, ph = split_theta(θ)
    p = vcat(design.p_known, ph)
    n = design.n
    d = draw_degrees(rng, μd, σd, n; integer = false)
    Y = _counts(Y, n, length(p))
    for k in eachindex(p), i in 1:n
        Y[i, k] = _rpois(rng, d[i] * η.q[i] * p[k])
    end
    Y, (; d, q = η.q)
end
