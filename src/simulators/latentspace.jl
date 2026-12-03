# Latent-space NSUM (ported from legacy/latent_nsum.jl).
#
# The revision plan merges this geometry into the clustered-community model.
# This port keeps it available as a nested special case and for comparison
# with the legacy results.

"""
    LatentSpaceNSUM(; τ_dist = Uniform(0.3, 2.0), σμ_dist = Uniform(0.5, 2.0),
                      known_structure = false)

Respondent positions are z_i ~ N(0, I₂) and population centres are
μ_k ~ N(0, σ_μ² I₂). The activation W_ik = exp(−‖z_i − μ_k‖² / 2τ²) is
normalised over the sampled respondents so that mean_i W_ik = 1, which keeps
the realised marginal prevalence equal to p_k. Counts are
y_ik ~ Poisson(d_i p_k W_ik), with d_i continuous.

`known_structure = false` (the legacy behaviour) keeps the known populations
diffuse, so their W ≡ 1.
"""
Base.@kwdef struct LatentSpaceNSUM <: ARDModel
    τ_dist::UnivariateDistribution = Uniform(0.3, 2.0)
    σμ_dist::UnivariateDistribution = Uniform(0.5, 2.0)
    known_structure::Bool = false
end
model_name(::LatentSpaceNSUM) = "latent"

function sample_nuisance(m::LatentSpaceNSUM, design::ARDDesign, rng::AbstractRNG)
    τ = rand(rng, m.τ_dist); σμ = rand(rng, m.σμ_dist)
    Kc = m.known_structure ? K_total(design) : K_hidden(design)
    (; τ, σμ, z = randn(rng, design.n, 2), μ = σμ .* randn(rng, Kc, 2))
end

function _activations(z, μ, τ)
    W = [exp(-((z[i, 1] - μ[k, 1])^2 + (z[i, 2] - μ[k, 2])^2) / (2τ^2))
         for i in axes(z, 1), k in axes(μ, 1)]
    W ./ mean(W; dims = 1)
end

function simulate_full(m::LatentSpaceNSUM, θ::AbstractVector, η::NamedTuple,
                       design::ARDDesign, rng::AbstractRNG; Y::Union{Nothing, Matrix{Int}} = nothing)
    μd, σd, ph = split_theta(θ)
    p = vcat(design.p_known, ph)
    n, Kk = design.n, K_known(design)
    Wc = _activations(η.z, η.μ, η.τ)
    W = m.known_structure ? Wc : hcat(ones(n, Kk), Wc)
    d = draw_degrees(rng, μd, σd, n; integer = false)
    Y = _counts(Y, n, length(p))
    for k in eachindex(p), i in 1:n
        Y[i, k] = _rpois(rng, d[i] * p[k] * W[i, k])
    end
    Y, (; d, W)
end
