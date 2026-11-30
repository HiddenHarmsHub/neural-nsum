# The common simulator interface.

"""
    ARDModel

Abstract supertype of every ARD data-generating process. A model stores its
nuisance **priors**. The nuisance values η are drawn per data set by
[`sample_nuisance`](@ref).

Required methods:
- `sample_nuisance(model, design, rng) -> NamedTuple`
- `simulate_full(model, θ, η, design, rng) -> (Y, latent)`, where `latent`
  includes at least `d` (the per-respondent degrees)
- `model_name(model) -> String`
"""
abstract type ARDModel end

function sample_nuisance end
function simulate_full end
function model_name end

"""
    simulate(model, θ, design; rng) -> Matrix{Int}

Draw η from the nuisance prior, then simulate `Y` given (θ, η).
"""
function simulate(model::ARDModel, θ::AbstractVector, design::ARDDesign;
                  rng::AbstractRNG = Random.default_rng())
    η = sample_nuisance(model, design, rng)
    first(simulate_full(model, θ, η, design, rng))
end

"""
    simulate_data(model, θ, design; rng) -> ARDData
"""
simulate_data(model::ARDModel, θ::AbstractVector, design::ARDDesign;
              rng::AbstractRNG = Random.default_rng()) =
    ARDData(simulate(model, θ, design; rng), design)

# ---- shared helpers --------------------------------------------------------

"""
    split_theta(θ) -> (μ_d, σ_d, p_hidden)

`θ` uses natural-log hidden prevalences. This returns them back on the linear
scale.
"""
@inline function split_theta(θ::AbstractVector)
    Float64(θ[1]), Float64(θ[2]), exp.(Float64.(θ[3:end]))
end

"""
    draw_degrees(rng, μ, σ, n; integer)

Draw log d ~ N(μ, σ²). Binomial models need `integer = true`, which rounds
and floors at 1. Poisson models keep d continuous, so the HMC positive control
(which has a continuous d) is exactly well specified.
"""
function draw_degrees(rng::AbstractRNG, μ::Real, σ::Real, n::Int; integer::Bool)
    d = exp.(μ .+ σ .* randn(rng, n))
    integer ? max.(1, round.(Int, d)) : d
end

@inline _rpois(rng, λ) = λ <= 0 ? 0 : rand(rng, Poisson(λ))
@inline _rbinom(rng, n, p) = p <= 0 ? 0 : (p >= 1 ? n : rand(rng, Binomial(n, p)))
