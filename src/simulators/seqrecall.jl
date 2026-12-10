# Sequential enumerate-or-estimate NSUM: a survey-response model.
#
# Top of the response ladder:  standard ⊂ recall-subset ⊂ sequential recall.
# Design: docs/revision/suggested_changes.md §B. G1 evidence:
# results/signatures/summary.md (concavity slope 0.45; 88% of responses ≥ 10 on
# multiples of 5; item-level position trend; cluster ICC, which may come from
# interviewers).
#
# Generative model
# ----------------
# Respondent i in cluster c answers the count items in questionnaire order
# (`answer_order(design)`). The alters the respondent counts as members of k
# are x_ik ~ Poisson(d_i p_k τ_k), where τ_k is the population's visibility
# (see below):
#   log d_i ~ N(μ_d, σ_d²),  q_i ~ Beta(m_q κ_q, (1 − m_q) κ_q)
#   α_i = α₀ + s_α e_i,  β_i = β₀ + s_β f_i,  v_ck ~ N(0, 1)        (e, f ~ N(0,1))
#   Pr(enumerate) = logistic(α_i − κ log(1 + x_ik) − γ log(1 + F_i,k−1))
#   enumerate:  y_ik ~ Bin(x_ik, logistic(logit q_i + s_I v_ck)),       F += y_ik
#   estimate:   y_ik = H(x_ik^ζ exp(β_i + s_I v_ck + s_ε ε_ik)),        F += c₀
# F_i0 = 0, and every unmodelled instrument item asked before item k (for ESPHS:
# civil servants, judges, TB, deaths, and the 28 summation items between the
# known and hidden blocks) adds c₀ to F, as if it had been answered by
# estimation. H heaps to a multiple of 10 with probability h₁₀ when z ≥ t₁₀,
# otherwise to a multiple of 5 with probability h₅ when z ≥ t₅, otherwise
# rounds.
#
# Visibility τ_k (added after the P2 prior predictive checks)
#   log τ_k = −ψ log(p_k / p_ref) + s_τ e_k + h · 1{k hidden},   e_k ~ N(0, 1)
# τ_k is a per-population reporting multiplier. It combines the degree ratio
# (members of k know more or fewer people than average), transmission
# (whether the respondent knows the alter is in k) and false inclusion (for
# example, confusing similar names). These are the generalized-NSUM
# components (Feehan & Salganik 2016). ψ is a reporting-curve slope: rare
# populations are over-reported relative to common ones, as in the name
# calibration of McCormick, Salganik & Zheng (2010). It is what produces the
# ESPHS concavity (slope 0.45, also 0.42 within names and 0.41 within
# occupations). At ESPHS counts (mostly x < 2) almost every answer is an
# enumeration, so the regime switch and ζ alone cannot produce it; see
# results/prior_predictive/. p_ref is the geometric mean of the known
# prevalences, so τ ≈ 1 for a typical known population.
# Identification: the known populations identify ψ and s_τ. A hidden
# population's own e_k (and h) is not identified, so it enters the posterior
# for p_k through the prior. The model makes that sensitivity explicit
# instead of assuming τ ≡ 1. h is an extra visibility shift for the hidden
# populations (stigma, low transmission). It defaults to 0.
# `hidden_shift_dist` can be one distribution (a shared h) or a vector with
# one per hidden population (h_k). An empirical per-population prior comes
# from the DHS section 5 probe alters: `visibility_prior()`, from
# scripts/04_visibility_probe.jl. Such a prior already contains the
# population's own deviation from the curve, so with a vector the hidden
# populations get τ_k = curve · exp(h_k) and no extra s_τ e_k.
#
# Departure from the suggested design: ζ (the estimation exponent), with
# nesting value 1, lets estimates be compressed for large counts.
#
# v_ck is a cluster × item reporting effect: the interviewer team in
# cluster c, or local reporting norms, make item k more or less salient. It
# represents the G1 caveat that response style, not shared alters, could
# produce the cluster ICC. The DHS microdata, which have crossed interviewer
# ids, put the interviewer part of the residual correlation at about 0.006,
# against about 0.10–0.13 for the cluster part
# (results/esphs_dhs/interviewer_decomposition.csv). So any response-style
# share of the ICC would have to be local norms, not interviewers. It has to
# be item-specific. The G1 residuals divide by a degree estimated from the
# respondent's other items, so a respondent-level or cluster-level reporting
# multiplier cancels out of them and cannot produce a residual ICC.
#
# Community exposure (`community = :latent`; added after the second prior predictive check,
# 2026-12-09). Neither ladder alone reproduces ESPHS: the clustered models miss concavity,
# heaping, overdispersion and the position slopes, and SeqRecall misses the cross-population
# correlation structure (2nd/3rd residual eigenvalues). The combined model, the top of both
# ladders, takes the true counts from the clustered model's latent-space community geometry:
#   x_ik ~ Poisson(d_i p_k τ_k r_ck),  r_ck = p̃_ck / p_k,  p̃_ck = a φ_ck + (1 − a) p_k
#   log d_i = μ_d + σ_d (√ρ_d u_c + √(1 − ρ_d) ε_i),  u_c, ε_i ~ N(0, 1)
# where φ_ck is cluster c's prevalence of k from `latent_community` (clusters at z_c,
# populations at μ_k, kernel width ℓ), so Σ_c (m_c/n) r_ck = 1 and E[x_ik] = E[d] p_k τ_k as
# without communities; log d_i stays N(μ_d, σ_d²) marginally. Respondents in a cluster share
# r_ck, which gives the residual ICC; r comes from a 2-D latent space, so nearby populations
# vary together across clusters, which gives the low-rank residual correlation structure.
# The clustered model's local pool of shared alters is left out: shared rates are enough to
# reach the ESPHS signatures and are much cheaper to simulate. The hidden populations take
# part in the geometry, so their community exposure, like their visibility, is partly prior.
# Nesting: a = 0 and ρ_d = 0 give exactly `community = :none` (unit-tested).
#
# Nesting. ψ = s_τ = h = 0 gives τ ≡ 1. Then α₀ → ∞ with s_α = 0 and s_I = 0 means
# always enumerate: y ~ Poisson(d q p),
# which is `RecallSubsetNSUM`. Adding q ≡ 1 gives standard Poisson NSUM.
#
# Estimand. θ keeps its meaning: μ_d, σ_d are the log *true*-degree moments,
# and p_k the true prevalence. The response process distorts reports, so
# basic NSUM is biased under this model. That is deliberate: the model
# predicts a systematic bias for rare populations (enumerated, distorted by q
# and over-reported through ψ) relative to common known ones (estimated,
# distorted by β and ζ).
#
# Why the likelihood is intractable: F_ik depends on the unobserved sequence
# of regimes and enumerated counts, and an observed "10" may be either an
# enumeration or a heaped estimate. So p(y_i,1:K | ·) is a nonlinear,
# non-Gaussian state-space model in question order and does not factorise over k.

"""
    SeqRecallNSUM(; ...)

The sequential enumerate-or-estimate response model. See the file header.
Every keyword is the prior of one nuisance parameter, drawn once per data set:

| keyword | parameter | default prior | nesting value |
|---|---|---|---|
| `mq_dist`, `κq_dist` | recall q_i ~ Beta | U(0.3, 0.95), U(2, 50) | q ≡ 1 |
| `α0_dist`, `sα_dist` | enumeration propensity | U(−1, 4), U(0, 1.5) | α₀ → ∞ |
| `κ_dist` | size dependence of the switch | U(0, 2.5) | 0 |
| `γ_dist` | fatigue | U(0, 0.5) | 0 |
| `c0_dist` | estimation burden added to F | U(0, 5) | 0 |
| `β0_dist`, `sβ_dist` | estimation bias | U(−1.5, 0.5), U(0, 0.8) | — |
| `ζ_dist` | estimation exponent | U(0.4, 1) | 1 |
| `sε_dist` | per-item estimation noise | U(0.1, 0.8) | — |
| `h5_dist`, `h10_dist` | heaping probabilities | U(0.3, 0.95) | 0 |
| `sI_dist` | cluster × item reporting effect (logit q and log β scale) | U(0, 0.6) | 0 |
| `ψ_dist` | visibility slope on log p | U(0, 0.8) | 0 |
| `sτ_dist` | per-population visibility scatter | U(0, 1) | 0 |
| `hidden_shift_dist` | extra log-visibility of the hidden populations: one distribution (shared h) or a vector (h_k; then no hidden s_τ scatter). See `visibility_prior()` | Dirac(0) | 0 |

`community = :latent` adds the clustered latent-space community exposure (see the file
header); `:none` (the default) leaves it out and draws none of its nuisance values, so the
random stream is the same as before it existed. Its priors:

| keyword | parameter | default prior | nesting value |
|---|---|---|---|
| `a_dist` | share of ties that follow the community structure | U(0, 0.9) | 0 |
| `ℓ_dist` | kernel width of the latent space | U(0.3, 2) | ∞ |
| `σμ_dist` | spread of the population centres | U(0.5, 2) | — |
| `ρd_dist` | share of log-degree variance at the cluster level | U(0, 0.25) | 0 |

These are `ClusteredNSUM`'s defaults (its `τ_dist` is `ℓ_dist` here).

`t5`, `t10` are the heaping thresholds (fixed). The defaults are 5 and 10.

`fast_binomial = true` draws the recall step y | x with [`_rbinom_fast`](@ref) instead of
Distributions: the same distribution, a different random stream, and a faster simulator.
It is off by default, so `pc_seqrecall_sub150` (whose test sets the saved HMC fits match)
and the Geweke test keep their exact draws; the ESPHS configs switch it on.
In ESPHS, 5 and 10 are both heavily over-represented
(`results/signatures/heaping_hist.csv`).
"""
Base.@kwdef struct SeqRecallNSUM <: ARDModel
    mq_dist::UnivariateDistribution = Uniform(0.3, 0.95)
    κq_dist::UnivariateDistribution = Uniform(2.0, 50.0)
    α0_dist::UnivariateDistribution = Uniform(-1.0, 4.0)
    sα_dist::UnivariateDistribution = Uniform(0.0, 1.5)
    κ_dist::UnivariateDistribution = Uniform(0.0, 2.5)
    γ_dist::UnivariateDistribution = Uniform(0.0, 0.5)
    c0_dist::UnivariateDistribution = Uniform(0.0, 5.0)
    β0_dist::UnivariateDistribution = Uniform(-1.5, 0.5)
    sβ_dist::UnivariateDistribution = Uniform(0.0, 0.8)
    ζ_dist::UnivariateDistribution = Uniform(0.4, 1.0)
    sε_dist::UnivariateDistribution = Uniform(0.1, 0.8)
    h5_dist::UnivariateDistribution = Uniform(0.3, 0.95)
    h10_dist::UnivariateDistribution = Uniform(0.3, 0.95)
    sI_dist::UnivariateDistribution = Uniform(0.0, 0.6)
    ψ_dist::UnivariateDistribution = Uniform(0.0, 0.8)
    sτ_dist::UnivariateDistribution = Uniform(0.0, 1.0)
    hidden_shift_dist::Union{UnivariateDistribution, Vector{<:UnivariateDistribution}} = Dirac(0.0)
    t5::Float64 = 5.0
    t10::Float64 = 10.0
    fast_binomial::Bool = false
    community::Symbol = :none
    a_dist::UnivariateDistribution = Uniform(0.0, 0.9)
    ℓ_dist::UnivariateDistribution = Uniform(0.3, 2.0)
    σμ_dist::UnivariateDistribution = Uniform(0.5, 2.0)
    ρd_dist::UnivariateDistribution = Uniform(0.0, 0.25)
end
model_name(m::SeqRecallNSUM) = m.community === :none ? "seqrecall" : "seqrecall_" * String(m.community)

_check(m::SeqRecallNSUM) =
    m.community in (:none, :latent) || error("SeqRecallNSUM: community must be :none or :latent")

function sample_nuisance(m::SeqRecallNSUM, design::ARDDesign, rng::AbstractRNG)
    _check(m)
    η = _seqrecall_nuisance(m, design, rng)
    m.community === :none && return η
    # drawn after the response nuisances, so those keep their values for a given rng
    a = rand(rng, m.a_dist); ρ_d = rand(rng, m.ρd_dist)
    (; π, ω, τ, σμ, z, μ) = latent_community(rng, design, m.ℓ_dist, m.σμ_dist)
    u = randn(rng, length(π))
    merge(η, (; a, ρ_d, u, π, ω, ℓ = τ, σμ, z, μ))
end

function _seqrecall_nuisance(m::SeqRecallNSUM, design::ARDDesign, rng::AbstractRNG)
    sizes = _design_consts(design).sizes
    C = length(sizes)
    (; mq = rand(rng, m.mq_dist), κq = rand(rng, m.κq_dist),
       α0 = rand(rng, m.α0_dist), sα = rand(rng, m.sα_dist),
       κ = rand(rng, m.κ_dist), γ = rand(rng, m.γ_dist), c0 = rand(rng, m.c0_dist),
       β0 = rand(rng, m.β0_dist), sβ = rand(rng, m.sβ_dist),
       ζ = rand(rng, m.ζ_dist), sε = rand(rng, m.sε_dist),
       h5 = rand(rng, m.h5_dist), h10 = rand(rng, m.h10_dist),
       sI = rand(rng, m.sI_dist), v = randn(rng, C, K_total(design)),
       ψ = rand(rng, m.ψ_dist), sτ = rand(rng, m.sτ_dist), h = _draw_shift(rng, m.hidden_shift_dist, design),
       e = _visibility_scatter(rng, m.hidden_shift_dist, design))
end

"""
    heap(rng, z; h5, h10, t5 = 5, t10 = 10) -> Int

The heaping operator H: z ≥ t10 goes to the nearest multiple of 10 with
probability h10; otherwise z ≥ t5 goes to the nearest multiple of 5 with
probability h5; otherwise z is rounded.
"""
function heap(rng::AbstractRNG, z::Real; h5::Real, h10::Real, t5::Real = 5.0, t10::Real = 10.0)
    z = max(Float64(z), 0.0)
    z >= t10 && rand(rng) < h10 && return 10 * round(Int, z / 10)
    z >= t5 && rand(rng) < h5 && return 5 * round(Int, z / 5)
    round(Int, z)
end

# x^ζ for integer x ≥ 0 (the same value as x^ζ), from the per-data-set cache when x is small
const _POW_CACHE_N = 1024
@inline function _pow_cached!(cache::Vector{Float64}, x::Int, ζ::Real)
    0 <= x < length(cache) || return x^ζ
    @inbounds v = cache[x + 1]
    isnan(v) || return v
    v = x^ζ
    @inbounds cache[x + 1] = v
    v
end

@inline _logistic(x) = x >= 0 ? 1 / (1 + exp(-x)) : (e = exp(x); e / (1 + e))

simulate_full(m::SeqRecallNSUM, θ::AbstractVector, η::NamedTuple, design::ARDDesign, rng::AbstractRNG;
              Y::Union{Nothing, Matrix{Int}} = nothing) =
    _seqrecall(m, θ, η, design, rng, true; Y)

# `simulate` discards the latents, so skip storing x and the regime indicators
# (the same draws, in the same order, so the same Y for a given rng)
function simulate(m::SeqRecallNSUM, θ::AbstractVector, design::ARDDesign;
                  rng::AbstractRNG = Random.default_rng(), Y::Union{Nothing, Matrix{Int}} = nothing)
    η = sample_nuisance(m, design, rng)
    first(_seqrecall(m, θ, η, design, rng, false; Y))
end

function _seqrecall(m::SeqRecallNSUM, θ::AbstractVector, η::NamedTuple,
                    design::ARDDesign, rng::AbstractRNG, keep_latent::Bool;
                    Y::Union{Nothing, Matrix{Int}} = nothing)
    _check(m)
    μd, σd, ph = split_theta(θ)
    length(ph) == K_hidden(design) || error("θ has $(length(ph)) prevalences; design has $(K_hidden(design))")
    p = vcat(design.p_known, ph)
    K = length(p)
    comm = m.community !== :none
    # community exposure multipliers r_ck = p̃_ck / p_k (C × K); with a = 0 exactly 1
    r = comm ? (η.a .* block_prevalences(p, η.π, η.ω) .+ (1 - η.a) .* p') ./ p' : ones(0, 0)
    τ = visibility_factors(p, K_known(design); ψ = η.ψ, sτ = η.sτ, h = η.h, e = η.e,
                           p_ref = reference_prevalence(design))
    dc = _design_consts(design)                           # shared, read-only
    order, gaps, cid = dc.order, dc.gaps, dc.cid
    n = design.n
    qdist = η.κq == Inf ? nothing : Beta(η.mq * η.κq, (1 - η.mq) * η.κq)

    Y = _counts(Y, n, K)
    X = keep_latent ? Matrix{Int}(undef, n, K) : Matrix{Int}(undef, 0, 0)
    E = keep_latent ? falses(n, K) : falses(0, 0)       # true where the item was enumerated
    A = keep_latent ? zeros(n) : zeros(0); Bv = keep_latent ? zeros(n) : zeros(0)   # α_i, β_i
    d = if comm                          # with a cluster-level degree effect; the same randn draws
        sρ, sε = sqrt(η.ρ_d), sqrt(1 - η.ρ_d)
        dd = randn(rng, n)
        for i in 1:n
            dd[i] = exp(μd + σd * (sρ * η.u[cid[i]] + sε * dd[i]))
        end
        dd
    else
        draw_degrees(rng, μd, σd, n; integer = false)
    end
    q = isnothing(qdist) ? fill(η.mq, n) : rand(rng, qdist, n)
    # x^ζ for small integer x, cached for this data set (NaN = not yet computed)
    powc = fill(NaN, _POW_CACHE_N)
    for i in 1:n
        c = cid[i]
        α = η.α0 + η.sα * randn(rng)
        β = η.β0 + η.sβ * randn(rng)
        keep_latent && (A[i] = α; Bv[i] = β)
        lq = log(q[i]) - log1p(-q[i])
        F = 0.0
        for (j, k) in enumerate(order)
            F += gaps[j] * η.c0
            x = _rpois(rng, comm ? d[i] * p[k] * τ[k] * r[c, k] : d[i] * p[k] * τ[k])
            keep_latent && (X[i, k] = x)
            logit = α - η.κ * _log1p_int(x) - η.γ * log1p(F)
            vk = η.sI * η.v[c, k]
            if rand(rng) < _logistic(logit)
                pr = η.sI == 0 ? q[i] : _logistic(lq + vk)
                y = m.fast_binomial ? _rbinom_fast(rng, x, pr) : _rbinom(rng, x, pr)
                F += y
                keep_latent && (E[i, k] = true)
            else
                y = x == 0 ? 0 :
                    heap(rng, _pow_cached!(powc, x, η.ζ) * exp(β + vk + η.sε * randn(rng)); h5 = η.h5, h10 = η.h10,
                         t5 = m.t5, t10 = m.t10)
                F += η.c0
            end
            Y[i, k] = y
        end
    end
    Y, (; d, q, x = X, enumerated = E, τ, α = A, β = Bv, r)
end

_draw_shift(rng, d::UnivariateDistribution, design) = fill(rand(rng, d), K_hidden(design))
function _draw_shift(rng, d::Vector{<:UnivariateDistribution}, design)
    length(d) == K_hidden(design) || error("hidden_shift_dist has $(length(d)) entries; design has $(K_hidden(design)) hidden populations")
    [rand(rng, x) for x in d]
end
# a per-population h_k prior already includes the population's own deviation, so the hidden e_k are set to 0
_visibility_scatter(rng, ::UnivariateDistribution, design) = randn(rng, K_total(design))
_visibility_scatter(rng, ::Vector{<:UnivariateDistribution}, design) =
    vcat(randn(rng, K_known(design)), zeros(K_hidden(design)))

"""
    visibility_prior(path = results/visibility/h_prior.csv; populations = ESPHS_HIDDEN, scale = 1.0)
        -> Vector{Normal}

The per-population prior h_k ~ Normal(mean, scale · sd) estimated from the DHS
section 5 probe alters by `scripts/04_visibility_probe.jl`, in the order of
`populations`. Use it as `SeqRecallNSUM(hidden_shift_dist = visibility_prior())`.
`scale > 1` widens it, for sensitivity analyses.
"""
function visibility_prior(path::AbstractString = joinpath(@__DIR__, "..", "..", "results", "visibility", "h_prior.csv");
                          populations = ESPHS_HIDDEN, scale::Real = 1.0)
    df = CSV.read(path, DataFrame)
    map(populations) do pop
        r = df[df.population .== pop, :]
        nrow(r) == 1 || error("no visibility prior for $pop in $path")
        Normal(r.prior_mean[1], scale * r.prior_sd[1])
    end
end

"""Geometric mean of the known prevalences: the population at which visibility τ ≈ 1."""
reference_prevalence(design::ARDDesign) = exp(mean(log.(design.p_known)))

"""
    visibility_factors(p, Kk; ψ, sτ, h, e, p_ref) -> Vector

τ_k = exp(−ψ log(p_k/p_ref) + sτ e_k + h_k·1{k > Kk}), the per-population
reporting multipliers. Columns `1:Kk` are the known populations. `h` is a
scalar (shared) or a vector with one entry per hidden population.
"""
function visibility_factors(p::AbstractVector, Kk::Int; ψ::Real, sτ::Real, h,
                            e::AbstractVector, p_ref::Real)
    hk(k) = k <= Kk ? 0.0 : (h isa Real ? h : h[k - Kk])
    [exp(-ψ * log(p[k] / p_ref) + sτ * e[k] + hk(k)) for k in eachindex(p)]
end
