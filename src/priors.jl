# Priors on θ = [μ_d, σ_d, log p_1, …, log p_K] (natural-log prevalences).

"""
    PrevalencePrior(dist, scale)

The prior on one hidden prevalence. `scale` names the variable that `dist` is
stated on:
- `:p`      `dist` is a distribution on the prevalence itself (for example Beta)
- `:log10p` `dist` is a distribution on log10 p (for example Uniform(-5, -1.5))
- `:logp`   `dist` is a distribution on the natural log of p

Whichever scale is used, samples are always returned as natural-log p.
"""
struct PrevalencePrior{D<:UnivariateDistribution}
    dist::D
    scale::Symbol
    function PrevalencePrior(dist::D, scale::Symbol = :p) where {D}
        scale in (:p, :log10p, :logp) || error("scale must be :p, :log10p or :logp")
        new{D}(dist, scale)
    end
end

function _draw_logp(pp::PrevalencePrior, rng::AbstractRNG)
    x = rand(rng, pp.dist)
    pp.scale === :p      && return log(x)
    pp.scale === :log10p && return x * log(10)
    return x
end

function _logp_bounds(pp::PrevalencePrior)
    lo, hi = minimum(pp.dist), maximum(pp.dist)
    if pp.scale === :p
        return (lo > 0 ? log(lo) : -Inf, min(log(hi), 0.0))
    elseif pp.scale === :log10p
        return (lo * log(10), hi * log(10))
    else
        return (lo, hi)
    end
end

"""
    NSUMPrior(μ_d, σ_d, p)

The prior on `θ = [μ_d, σ_d, log p_1, …, log p_K]`. Here `p` is a vector of
[`PrevalencePrior`](@ref)s, one per hidden population. Use different priors
for different hidden populations: an exchangeable prior makes the hidden
columns' labels non-identifiable to a permutation-invariant estimator only if
the data cannot distinguish them, but distinct priors are still the safer
default.
"""
struct NSUMPrior
    μ_d::UnivariateDistribution
    σ_d::UnivariateDistribution
    p::Vector{PrevalencePrior}
end

nparams(prior::NSUMPrior) = 2 + length(prior.p)

"""
    default_sim_prior(K = 3)

The prior that actually produced the submitted simulation study (see
`legacy/nsum_functions.jl:30`): μ_d ~ U(5, 6.5), σ_d ~ U(0.3, 1.0), and
p ~ Beta(2,200), Beta(2,600), Beta(1,1000). The manuscript's statement
"Beta(2,50)" was wrong.
"""
function default_sim_prior(K::Int = 3)
    K == 3 || error("default_sim_prior is defined for K = 3 hidden populations")
    NSUMPrior(Uniform(5.0, 6.5), Uniform(0.3, 1.0),
              [PrevalencePrior(Beta(2, 200)), PrevalencePrior(Beta(2, 600)),
               PrevalencePrior(Beta(1, 1000))])
end

"""
    esphs_sim_prior(K = 4; log10p = (-4.5, -1.5))

The prior for simulation studies at the ESPHS design (`esphs_design()`).
- μ_d ~ U(3, 6). The ESPHS Killworth degrees have mean log d̂ = 4.2 (d ≈ 67).
  `default_sim_prior`'s U(5, 6.5) does not cover that.
- σ_d ~ U(0.2, 1.2). The sd of log d̂ is 1.1, which includes Poisson noise in
  d̂, so the true σ_d is smaller.
- log10 p_k ~ U(−4.5, −1.5) for each hidden population. The ESPHS Killworth
  estimates are log10 p = −2.4, −3.6, −4.0 and −2.4. At n = 2405 and d ≈ 70,
  p = 10^−4.5 gives an expected total count λ_k = n E[d] p_k of about 5, which
  is the detection limit: below it, the data barely move the prior. See
  [`expected_hidden_counts`](@ref).

`sigma_d = (lo, hi)` changes the σ_d range. The posteriors for ESPHS sit at the
default upper bound of 1.2, so the follow-up configs (`*_sd25`) use (0.2, 2.5),
the range of the JSSAM analysis widened down to 0.2.
"""
function esphs_sim_prior(K::Int = 4; log10p = (-4.5, -1.5), sigma_d = (0.2, 1.2))
    NSUMPrior(Uniform(3.0, 6.0), Uniform(sigma_d...),
              [PrevalencePrior(Uniform(log10p...), :log10p) for _ in 1:K])
end

"""
    expected_hidden_counts(θ, design) -> Vector

λ_k = n E[d] p_k = n exp(μ_d + σ_d²/2) p_k for each hidden population: the
expected total number of reported alters under standard NSUM. Below about 5–10,
p_k is close to unidentified, a detection limit rather than an estimator failure.
"""
function expected_hidden_counts(θ::AbstractVector, design::ARDDesign)
    Ed = exp(θ[1] + θ[2]^2 / 2)
    design.n * Ed .* exp.(θ[3:end])
end

"""Draw one θ vector (Float64) from the prior."""
function sample_theta(prior::NSUMPrior, rng::AbstractRNG = Random.default_rng())
    vcat(rand(rng, prior.μ_d), rand(rng, prior.σ_d), [_draw_logp(pp, rng) for pp in prior.p])
end

"""Draw `m` θ vectors as a `d × m` Float32 matrix."""
function sample_thetas(prior::NSUMPrior, m::Integer, rng::AbstractRNG = Random.default_rng())
    Θ = Matrix{Float32}(undef, nparams(prior), m)
    for j in 1:m
        Θ[:, j] .= sample_theta(prior, rng)
    end
    Θ
end

"""
    parameter_bounds(prior) -> (lower, upper)

The support of each θ coordinate, where ±Inf marks an unbounded side.
"""
function parameter_bounds(prior::NSUMPrior)
    lo = [minimum(prior.μ_d), minimum(prior.σ_d)]
    hi = [maximum(prior.μ_d), maximum(prior.σ_d)]
    for pp in prior.p
        l, h = _logp_bounds(pp)
        push!(lo, l); push!(hi, h)
    end
    Float64.(lo), Float64.(hi)
end

function parameter_names(prior::NSUMPrior, hidden_names = ["p$k" for k in 1:length(prior.p)])
    vcat("mu_d", "sigma_d", ["log_" * String(h) for h in hidden_names])
end
parameter_names(prior::NSUMPrior, design::ARDDesign) = parameter_names(prior, design.hidden_names)

"""
    prior_quantiles(prior, probs; m = 100_000, rng)

Monte Carlo prior quantiles of each θ coordinate. Returns a `d × length(probs)`
matrix. Used to measure posterior contraction.
"""
function prior_quantiles(prior::NSUMPrior, probs; m::Int = 100_000,
                         rng::AbstractRNG = Random.default_rng())
    Θ = sample_thetas(prior, m, rng)
    reduce(vcat, [quantile(Float64.(Θ[i, :]), probs)' for i in 1:size(Θ, 1)])
end

# ---------------------------------------------------------------------------
# Bounding transforms
#
# The estimators work on an unbounded scale u = T(θ) and map back with T⁻¹.
# Every T is strictly increasing, and quantiles are equivariant under
# increasing maps, so T⁻¹(q_τ(u | Y)) = q_τ(θ | Y). This keeps every reported
# quantile inside the prior support. The legacy estimator had no bounds, so its
# intervals could leave the support (σ_d < 0.3, μ_d outside [5, 6.5]).
# ---------------------------------------------------------------------------

"""
    BoundedTransform(lower, upper)

Applies a strictly increasing map ℝ-valued per coordinate:
- both bounds finite: scaled logit
- lower bound only: log(θ − l)
- upper bound only: −log(u − θ)
- neither: identity
"""
struct BoundedTransform
    lower::Vector{Float64}
    upper::Vector{Float64}
end
BoundedTransform(prior::NSUMPrior) = BoundedTransform(parameter_bounds(prior)...)

const _EPS = 1e-6

function _fwd(x, l, h)
    if isfinite(l) && isfinite(h)
        z = clamp((x - l) / (h - l), _EPS, 1 - _EPS)
        return log(z) - log1p(-z)
    elseif isfinite(l)
        return log(max(x - l, _EPS))
    elseif isfinite(h)
        return -log(max(h - x, _EPS))
    else
        return x
    end
end

function _inv(u, l, h)
    if isfinite(l) && isfinite(h)
        return l + (h - l) / (1 + exp(-u))
    elseif isfinite(l)
        return l + exp(u)
    elseif isfinite(h)
        return h - exp(-u)
    else
        return u
    end
end

to_unbounded(T::BoundedTransform, θ::AbstractVector) = [_fwd(θ[i], T.lower[i], T.upper[i]) for i in eachindex(θ)]
from_unbounded(T::BoundedTransform, u::AbstractVector) = [_inv(u[i], T.lower[i], T.upper[i]) for i in eachindex(u)]
function to_unbounded(T::BoundedTransform, Θ::AbstractMatrix)
    out = similar(Θ)
    for j in axes(Θ, 2), i in axes(Θ, 1)
        out[i, j] = _fwd(Θ[i, j], T.lower[i], T.upper[i])
    end
    out
end
function from_unbounded(T::BoundedTransform, U::AbstractMatrix)
    out = similar(U)
    for j in axes(U, 2), i in axes(U, 1)
        out[i, j] = _inv(U[i, j], T.lower[i], T.upper[i])
    end
    out
end
