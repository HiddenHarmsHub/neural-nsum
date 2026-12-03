# Standard (conditionally independent) NSUM.

"""
    StandardNSUM(; count = :binomial)

Draws log d_i ~ N(μ_d, σ_d²), then y_ik | d_i independently. `count`
chooses the count model:
- `:binomial`  y_ik ~ Binomial(round(d_i), p_k)   (Killworth et al. 1998)
- `:poisson`   y_ik ~ Poisson(d_i p_k), with d_i continuous

The `:poisson` version is the model fitted by the HMC baseline
(`baselines/hmc_standard.jl`). The legacy code called that baseline
"Binomial-independent", but its likelihood was Poisson. Use `:poisson` for
the well-specified positive control.
"""
Base.@kwdef struct StandardNSUM <: ARDModel
    count::Symbol = :binomial
end
model_name(m::StandardNSUM) = "standard_" * String(m.count)

sample_nuisance(::StandardNSUM, ::ARDDesign, ::AbstractRNG) = NamedTuple()

function simulate_full(m::StandardNSUM, θ::AbstractVector, η::NamedTuple,
                       design::ARDDesign, rng::AbstractRNG; Y::Union{Nothing, Matrix{Int}} = nothing)
    μ, σ, ph = split_theta(θ)
    length(ph) == K_hidden(design) || error("θ has $(length(ph)) prevalences; design has $(K_hidden(design))")
    p = vcat(design.p_known, ph)
    n = design.n
    Y = _counts(Y, n, length(p))
    if m.count === :binomial
        d = draw_degrees(rng, μ, σ, n; integer = true)
        lq = _binom_lq.(p)
        for k in eachindex(p), i in 1:n
            Y[i, k] = _rbinom_fast(rng, d[i], p[k], lq[k])
        end
    elseif m.count === :poisson
        d = draw_degrees(rng, μ, σ, n; integer = false)
        for k in eachindex(p), i in 1:n
            Y[i, k] = _rpois(rng, d[i] * p[k])
        end
    else
        error("count must be :binomial or :poisson")
    end
    Y, (; d)
end
