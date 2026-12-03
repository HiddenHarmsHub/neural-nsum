# The common simulator interface.

"""
    ARDModel

Abstract supertype of every ARD data-generating process. A model stores its
nuisance **priors**. The nuisance values η are drawn per data set by
[`sample_nuisance`](@ref).

Required methods:
- `sample_nuisance(model, design, rng) -> NamedTuple`
- `simulate_full(model, θ, η, design, rng; Y = nothing) -> (Y, latent)`, where `latent`
  includes at least `d` (the per-respondent degrees). A given `Y` (n × K_total) is
  filled in place and returned (see [`_counts`](@ref)); otherwise a new one is allocated
- `model_name(model) -> String`
"""
abstract type ARDModel end

function sample_nuisance end
function simulate_full end
function model_name end

"""
    simulate(model, θ, design; rng, Y = nothing) -> Matrix{Int}

Draw η from the nuisance prior, then simulate `Y` given (θ, η). Pass a buffer `Y`
(n × K_total, `Matrix{Int}`) to fill it in place instead of allocating: the result
is then `Y` itself, so copy it before reusing the buffer if you need to keep it.
"""
function simulate(model::ARDModel, θ::AbstractVector, design::ARDDesign;
                  rng::AbstractRNG = Random.default_rng(), Y::Union{Nothing, Matrix{Int}} = nothing)
    η = sample_nuisance(model, design, rng)
    first(simulate_full(model, θ, η, design, rng; Y))
end

"""
    _counts(Y, n, K; zero = false) -> Matrix{Int}

The count matrix a simulator fills: the buffer `Y` if given (checked to be n × K, and
zeroed if `zero`), else a new one. Reusing a buffer changes no random draws, so the
simulated data are identical either way. The simulators that leave `zero = false` write
every entry.
"""
function _counts(Y::Union{Nothing, Matrix{Int}}, n::Int, K::Int; zero::Bool = false)
    Y === nothing && return zero ? zeros(Int, n, K) : Matrix{Int}(undef, n, K)
    size(Y) == (n, K) || error("count buffer is $(size(Y, 1)) × $(size(Y, 2)); the design needs $n × $K")
    zero && fill!(Y, 0)
    Y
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
    d = randn(rng, n)
    @. d = exp(μ + σ * d)                 # in place: the same draws and values, one allocation fewer
    integer ? max.(1, round.(Int, d)) : d
end

@inline _rpois(rng, λ) = λ <= 0 ? 0 : rand(rng, Poisson(λ))

# log1p(x) for integer x ≥ 0 from a table (bit-identical to log1p(x)); used in hot loops
const _LOG1P_INT = [log1p(Float64(x)) for x in 0:4095]
@inline _log1p_int(x::Integer) = 0 <= x < length(_LOG1P_INT) ? @inbounds(_LOG1P_INT[x + 1]) : log1p(x)
@inline _rbinom(rng, n, p) = p <= 0 ? 0 : (p >= 1 ? n : rand(rng, Binomial(n, p)))

"""
    _rbinom_fast(rng, n, p)

A Binomial(n, p) draw with the same distribution as [`_rbinom`](@ref) but a different
random stream. For min(p, 1 − p)·n < 10, which covers almost every NSUM count, it uses
sequential inversion (BINV; Kachitvichyanukul & Schmeiser 1988): one uniform, one
`exp`/`log1p` and about np + 1 multiplications. Distributions rebuilds a sampler on
every call and is about 3× slower there. Larger means fall back to Distributions.

Used by the binomial simulators of the standard, SBM and clustered models, the hot path of
training at the ESPHS design. `_rbinom` stays where saved results depend on its exact draws
(the SeqRecall recall step: the `pc_seqrecall_sub150` test sets that the HMC fits match).
Checked against the exact pmf in the tests.
"""
@inline _rbinom_fast(rng::AbstractRNG, n::Integer, p::Real) = _rbinom_fast(rng, n, p, _binom_lq(p))

"""
    _binom_lq(p) = log1p(−min(p, 1 − p))

The constant of [`_rbinom_fast`](@ref) for probability p. Simulators that draw many counts
with the same p compute it once (`_binom_lq.(p)`) and call `_rbinom_fast(rng, n, p, lq)`.
"""
@inline _binom_lq(p::Real) = (pp = Float64(p); log1p(-min(pp, 1 - pp)))

@inline function _rbinom_fast(rng::AbstractRNG, n::Integer, p::Real, lq::Float64)
    (n <= 0 || p <= 0) && return 0
    p >= 1 && return Int(n)
    flip = p > 0.5
    pp = flip ? 1 - Float64(p) : Float64(p)
    x = if n * pp >= 10
        rand(rng, Binomial(n, pp))
    else
        q = 1 - pp
        s = pp / q
        a = (n + 1) * s
        r = exp(n * lq)                  # P(X = 0) = q^n
        u = rand(rng)
        k = 0
        while u > r && k < n             # rounding can leave u > 0 after the last term
            u -= r
            k += 1
            r *= a / k - s               # P(X = k) / P(X = k − 1)
        end
        k
    end
    flip ? Int(n) - x : x
end
