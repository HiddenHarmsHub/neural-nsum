# Stochastic-block-model NSUM, with a prevalence-preserving mixing matrix.
#
# Fix relative to legacy/sbm_nsum.jl
# -----------------------------------
# The legacy simulator built the mixing matrix as M[b,b′] ∝ π_b′ · (ρ if b = b′
# else 1), normalised by row. That M does not satisfy π_b M_bb′ = π_b′ M_b′b, so
# the average tie rate over respondents, Σ_b π_b (Mφ)_bk, differs from p_k when
# ρ > 1. The "true p_k" handed to the estimator was then not the prevalence the
# data were generated from.
#
# Here we use the assortative-mixing form
#     M = λ I + (1 − λ) 1 πᵀ ,      λ ∈ [0, 1),
# which is reversible with respect to π. Then
#     Σ_b π_b (Mφ)_bk = Σ_b π_b φ_bk = p_k
# exactly, and the effective prevalence has the closed form
#     p̃_bk = λ φ_bk + (1 − λ) p_k.
# λ = 0 gives standard NSUM. λ is the excess within-block share of ties: a
# block-b respondent sends λ + (1 − λ)π_b of their ties within the block.
# (Legacy ρ = 20 with π_b = 0.2 corresponds to λ ≈ 0.79.)

"""
    SBMNSUM(; B = 5, λ_dist = Uniform(0, 0.9), π_conc = 2.0,
              ω_conc = 0.5, known_structure = true, ω_known_conc = 2.0, count = :binomial)

Each respondent belongs to a latent block b_i ~ Cat(π). Population k has
block-conditional prevalence φ_bk = p_k ω_bk / π_b, where ω_·k ~ Dir(ω_conc).
Counts are y_ik ~ Binomial(d_i, λ φ_{b_i k} + (1 − λ) p_k).

`count = :poisson` gives y_ik ~ Poisson(d_i (λ φ_{b_i k} + (1 − λ) p_k)) with
continuous d_i, and φ_bk = p_k ω_bk/π_b **uncapped**. A Poisson rate needs no
cap, and the marginal is still exactly p_k. This is the version the SBM HMC
gold standard fits exactly (`baselines/hmc_sbm.jl`): the block marginal is a
finite mixture.

`known_structure = true` gives the known populations block structure as well,
through ω_·k ~ Dir(ω_known_conc). The legacy simulator assumed the known
populations were uniform across blocks (`known_structure = false`). That
assumption is unrealistic, because first names and occupations are
homophilous, and it is what kept the HMC coverage on μ_d close to nominal.
"""
Base.@kwdef struct SBMNSUM <: ARDModel
    B::Int = 5
    λ_dist::UnivariateDistribution = Uniform(0.0, 0.9)
    π_conc::Float64 = 2.0
    ω_conc::Float64 = 0.5
    known_structure::Bool = true
    ω_known_conc::Float64 = 2.0
    count::Symbol = :binomial
end
model_name(m::SBMNSUM) = m.count === :poisson ? "sbm_poisson" : "sbm"

function sample_nuisance(m::SBMNSUM, design::ARDDesign, rng::AbstractRNG)
    π = rand(rng, Dirichlet(fill(m.π_conc, m.B)))
    λ = rand(rng, m.λ_dist)
    ωh = reduce(hcat, [rand(rng, Dirichlet(fill(m.ω_conc, m.B))) for _ in 1:K_hidden(design)])
    ωk = m.known_structure ?
        reduce(hcat, [rand(rng, Dirichlet(fill(m.ω_known_conc, m.B))) for _ in 1:K_known(design)]) :
        repeat(π, 1, K_known(design))          # ω_bk = π_b  ⇒  φ_bk = p_k
    (; π, λ, ω = hcat(ωk, ωh))
end

"""
    block_prevalences(p, π, ω) -> B × K matrix φ

φ_bk = p_k ω_bk / π_b, capped at 1. When the cap binds, the column is
rescaled by water-filling so that Σ_b π_b φ_bk = p_k still holds exactly.
"""
function block_prevalences(p::AbstractVector, π::AbstractVector, ω::AbstractMatrix)
    B, K = size(ω)
    φ = zeros(B, K)
    for k in 1:K
        raw = [p[k] * ω[b, k] / π[b] for b in 1:B]
        if all(raw .<= 1)
            φ[:, k] .= raw
        else
            # find c ≥ 1 with Σ_b π_b min(c·raw_b, 1) = p_k
            lo, hi = 1.0, 1.0 / max(minimum(raw[raw .> 0]), eps())
            g(c) = sum(π .* min.(c .* raw, 1.0)) - p[k]
            if g(1.0) >= 0   # cap reduces mass, so g(1) < 0 is the normal case
                φ[:, k] .= min.(raw, 1.0)
            else
                for _ in 1:100
                    mid = (lo + hi) / 2
                    g(mid) < 0 ? (lo = mid) : (hi = mid)
                end
                φ[:, k] .= min.(hi .* raw, 1.0)
            end
        end
    end
    φ
end

function simulate_full(m::SBMNSUM, θ::AbstractVector, η::NamedTuple,
                       design::ARDDesign, rng::AbstractRNG; Y::Union{Nothing, Matrix{Int}} = nothing)
    μ, σ, ph = split_theta(θ)
    p = vcat(design.p_known, ph)
    pois = m.count === :poisson
    m.count in (:binomial, :poisson) || error("count must be :binomial or :poisson")
    φ = pois ? (p' .* η.ω ./ η.π) : block_prevalences(p, η.π, η.ω)
    p̃ = η.λ .* φ .+ (1 - η.λ) .* p'                 # B × K
    n = design.n
    b = rand(rng, Categorical(η.π), n)
    d = draw_degrees(rng, μ, σ, n; integer = !pois)
    Y = _counts(Y, n, length(p))
    lq = pois ? p̃ : _binom_lq.(p̃)                  # (unused for Poisson)
    for k in eachindex(p), i in 1:n
        Y[i, k] = pois ? _rpois(rng, d[i] * p̃[b[i], k]) : _rbinom_fast(rng, d[i], p̃[b[i], k], lq[b[i], k])
    end
    Y, (; d, b, p̃)
end
