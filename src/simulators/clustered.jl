# Clustered-community NSUM: shared local networks within survey clusters.
#
# Top of the community ladder:  standard ⊂ SBM ⊂ clustered-community.
# Design: docs/revision/suggested_changes.md §A. G1 evidence:
# results/signatures/summary.md (residual ICC 0.086, log-degree ICC 0.094,
# block structure among the known populations).
#
# Generative model, for clusters c = 1..C with m_c respondents each
# -----------------------------------------------------------------
# Community. Each cluster has a community unit u_c with population-specific
# prevalences φ_{u k}, which average to p_k over the population:
#   :blocks  u_c = b_c ~ Cat(π), φ_bk = p_k ω_bk / π_b, ω_·k ~ Dir(·)  (the SBM)
#   :latent  u_c = c, with clusters at z_c ~ N(0, I₂) and population centres
#            μ_k ~ N(0, σ_μ² I₂); φ_ck ∝ p_k exp(−‖z_c − μ_k‖² / 2τ²), normalised so
#            that Σ_c (m_c/n) φ_ck = p_k. This is the legacy latent-space model's
#            geometry, moved from respondents to clusters (the agreed merge).
#   :none    φ_·k = p_k
# Local pool. S_c ~ 1 + Poisson(S̄) people, each a member of population k
#   independently with probability φ_{u_c k}. All respondents in the cluster
#   draw their local ties from this same pool.
# Respondent i in cluster c:
#   log d_i = μ_d + σ_d (√ρ_d v_c + √(1 − ρ_d) ε_i),  v_c, ε_i ~ N(0, 1)
#   L_i = min(Bin(d_i, λ_loc), S_c)                  local ties
#   A_i ⊂ pool, |A_i| = L_i, uniform without replacement
#   y_ik = Σ_{j ∈ A_i} 1{j ∈ k} + Bin(d_i − L_i, p̃_{u_c k})
#   p̃_uk = a φ_uk + (1 − a) p_k                      nonlocal ties (SBM mixing)
#
# Marginal estimand. Local and nonlocal ties both have expected rate φ_{u k},
# p̃_{u k} respectively, and both average to p_k over communities. So
# E[y_ik] = E[d_i] p_k for every k, whatever the nuisance values. The
# cluster-level degree effect leaves log d_i ~ N(μ_d, σ_d²) marginally, so
# μ_d and σ_d keep their meaning. (Unit-tested.)
#
# Nesting. λ_loc = 0 and ρ_d = 0 give the SBM with blocks assigned per cluster;
# `block_by = :respondent` gives exactly `SBMNSUM`. Adding a = 0 (or
# community = :none) gives standard Binomial NSUM.
#
# Why the likelihood is intractable: respondents in a cluster share the
# discrete pool (an S_c × K membership matrix), so p(Y | θ, η) does not
# factorise over respondents. Each respondent's local counts are a
# multivariate hypergeometric draw over the pool's membership patterns.
#
# The G1 caveat that interviewer or response-style effects could also produce
# the ICC is covered on the response ladder (`SeqRecallNSUM`'s interviewer ×
# item effect). This model covers shared alters and cluster-level degree. The
# cluster-level degree effect ρ_d produces the log-degree ICC (0.094 in ESPHS),
# but not the residual ICC, which divides by the respondent's estimated degree.

"""
    ClusteredNSUM(; community = :blocks, B = 5, block_by = :cluster,
                    a_dist = Uniform(0, 0.9), π_conc = 2.0, ω_conc = 0.5,
                    known_structure = true, ω_known_conc = 1.0,
                    τ_dist = Uniform(0.3, 2.0), σμ_dist = Uniform(0.5, 2.0),
                    local_dist = Uniform(0, 0.4), Sbar_dist = LogUniform(20, 2000),
                    ρd_dist = Uniform(0, 0.25))

The clustered-community ARD model. See the file header for the generative
model. Nuisance parameters, drawn per data set:
- `a`: assortativity of nonlocal ties (the SBM's λ)
- `λ_loc`: share of ties that go into the cluster's local pool
- `S̄`: mean pool size
- `ρ_d`: share of log-degree variance at the cluster level
- the community structure: `π`, `ω`, `b` for blocks; `z`, `μ`, `τ` for latent

Default prior ranges bracket the G1 signatures. `scripts/02_prior_predictive.jl`
checks them against ESPHS.
"""
Base.@kwdef struct ClusteredNSUM <: ARDModel
    community::Symbol = :blocks
    B::Int = 5
    block_by::Symbol = :cluster
    a_dist::UnivariateDistribution = Uniform(0.0, 0.9)
    π_conc::Float64 = 2.0
    ω_conc::Float64 = 0.5
    known_structure::Bool = true
    ω_known_conc::Float64 = 1.0
    τ_dist::UnivariateDistribution = Uniform(0.3, 2.0)
    σμ_dist::UnivariateDistribution = Uniform(0.5, 2.0)
    local_dist::UnivariateDistribution = Uniform(0.0, 0.4)
    Sbar_dist::UnivariateDistribution = LogUniform(20.0, 2000.0)
    ρd_dist::UnivariateDistribution = Uniform(0.0, 0.25)
end
model_name(m::ClusteredNSUM) = "clustered_" * String(m.community)

function _check(m::ClusteredNSUM)
    m.community in (:blocks, :latent, :none) || error("community must be :blocks, :latent or :none")
    m.block_by in (:cluster, :respondent) || error("block_by must be :cluster or :respondent")
    m.block_by === :respondent && m.community !== :blocks &&
        error("block_by = :respondent needs community = :blocks")
end

"""
    latent_community(rng, design, τ_dist, σμ_dist; known_structure = true) -> (; π, ω, τ, σμ, z, μ)

The latent-space community geometry of `ClusteredNSUM(community = :latent)`, also used by
`SeqRecallNSUM(community = :latent)`. Clusters sit at z_c ~ N(0, I₂) and populations at
μ_k ~ N(0, σ_μ² I₂). ω_ck ∝ π_c exp(−‖z_c − μ_k‖² / 2τ²) is population k's share across
clusters (each column sums to 1), with π_c = m_c / n the cluster weights. So
φ_ck = p_k ω_ck / π_c (see [`block_prevalences`](@ref)) averages to p_k over respondents.
With `known_structure = false` only the hidden populations get a centre; the known ones are
spread evenly (ω_ck = π_c).
"""
function latent_community(rng::AbstractRNG, design::ARDDesign, τ_dist::UnivariateDistribution,
                          σμ_dist::UnivariateDistribution; known_structure::Bool = true)
    sizes = _design_consts(design).sizes
    C = length(sizes)
    Kk, Kh = K_known(design), K_hidden(design)
    τ = rand(rng, τ_dist); σμ = rand(rng, σμ_dist)
    z = randn(rng, C, 2)
    μ = σμ .* randn(rng, known_structure ? Kk + Kh : Kh, 2)
    π = sizes ./ design.n
    Kern = [exp(-((z[c, 1] - μ[k, 1])^2 + (z[c, 2] - μ[k, 2])^2) / (2τ^2))
            for c in 1:C, k in axes(μ, 1)]
    ωc = π .* Kern
    ωc ./= sum(ωc; dims = 1)
    ω = known_structure ? ωc : hcat(repeat(π, 1, Kk), ωc)
    (; π, ω, τ, σμ, z, μ)
end

function sample_nuisance(m::ClusteredNSUM, design::ARDDesign, rng::AbstractRNG)
    _check(m)
    dc = _design_consts(design); cid, sizes = dc.cid, dc.sizes   # shared, read-only
    C = length(sizes)
    Kk, Kh = K_known(design), K_hidden(design)
    a = rand(rng, m.a_dist)
    λ_loc = rand(rng, m.local_dist)
    S̄ = rand(rng, m.Sbar_dist)
    ρ_d = rand(rng, m.ρd_dist)
    S = 1 .+ rand(rng, Poisson(S̄), C)
    v = randn(rng, C)
    if m.community === :blocks
        π = rand(rng, Dirichlet(fill(m.π_conc, m.B)))
        ωh = reduce(hcat, [rand(rng, Dirichlet(fill(m.ω_conc, m.B))) for _ in 1:Kh])
        ωk = m.known_structure ?
            reduce(hcat, [rand(rng, Dirichlet(fill(m.ω_known_conc, m.B))) for _ in 1:Kk]) :
            repeat(π, 1, Kk)
        unit = m.block_by === :cluster ? rand(rng, Categorical(π), C) :
                                         rand(rng, Categorical(π), design.n)
        return (; a, λ_loc, S̄, ρ_d, S, v, π, ω = hcat(ωk, ωh), unit)
    elseif m.community === :latent
        (; π, ω, τ, σμ, z, μ) = latent_community(rng, design, m.τ_dist, m.σμ_dist; known_structure = m.known_structure)
        return (; a, λ_loc, S̄, ρ_d, S, v, π, ω, unit = collect(1:C), τ, σμ, z, μ)
    else
        return (; a, λ_loc, S̄, ρ_d, S, v, π = [1.0], ω = ones(1, Kk + Kh), unit = ones(Int, C))
    end
end

function simulate_full(m::ClusteredNSUM, θ::AbstractVector, η::NamedTuple,
                       design::ARDDesign, rng::AbstractRNG; Y::Union{Nothing, Matrix{Int}} = nothing)
    _check(m)
    μd, σd, ph = split_theta(θ)
    length(ph) == K_hidden(design) || error("θ has $(length(ph)) prevalences; design has $(K_hidden(design))")
    p = vcat(design.p_known, ph)
    K = length(p)
    dc = _design_consts(design)                           # shared, read-only
    cid, sizes, byc = dc.cid, dc.sizes, dc.byc
    C = length(sizes)
    n = design.n
    φ = block_prevalences(p, η.π, η.ω)                     # U × K
    p̃ = η.a .* φ .+ (1 - η.a) .* p'
    lq = _binom_lq.(p̃)
    per_resp = m.block_by === :respondent

    # Clusters are processed one at a time, reusing a single permutation,
    # mask and member buffer: the pool for cluster c is drawn, then all of
    # c's respondents draw from it. (Allocation-light: the previous version
    # allocated an index range per item and cluster, about 10 MiB per ESPHS
    # data set, and garbage collection limited thread scaling.)
    sρ, sε = sqrt(η.ρ_d), sqrt(1 - η.ρ_d)
    d = zeros(Int, n)
    Y = _counts(Y, n, K; zero = true)
    L = zeros(Int, n)
    Smax = maximum(η.S)
    perm = Vector{Int}(undef, Smax)
    mask = falses(Smax)
    members = [Int[] for _ in 1:K]           # pool members of population k, for the current cluster
    for c in 1:C
        S = η.S[c]
        φc = per_resp ? p : view(φ, η.unit[c], :)
        for k in 1:K
            _bernoulli_subset!(members[k], mask, rng, S, φc[k])
        end
        for t in 1:S
            perm[t] = t
        end
        for i in byc[c]
            d[i] = max(1, round(Int, exp(μd + σd * (sρ * η.v[c] + sε * randn(rng)))))
            u = per_resp ? η.unit[i] : η.unit[c]
            Li = η.λ_loc > 0 ? min(_rbinom_fast(rng, d[i], η.λ_loc), S) : 0
            L[i] = Li
            if Li > 0
                for t in 1:Li                               # partial Fisher–Yates
                    j = rand(rng, t:S)
                    perm[t], perm[j] = perm[j], perm[t]
                    mask[perm[t]] = true
                end
                for k in 1:K
                    cnt = 0
                    for j in members[k]
                        cnt += mask[j]
                    end
                    Y[i, k] = cnt
                end
                for t in 1:Li
                    mask[perm[t]] = false
                end
            end
            nl = d[i] - Li
            for k in 1:K
                Y[i, k] += _rbinom_fast(rng, nl, p̃[u, k], lq[u, k])
            end
        end
    end
    Y, (; d, L, cluster = cid, p̃, φ)
end

"""
    _bernoulli_subset!(out, seen, rng, S, q)

Fill `out` with the indices j ∈ 1:S that are included independently with
probability q: M ~ Bin(S, q), then M distinct indices uniformly by Floyd's
algorithm (O(M), no allocation beyond `out`). `seen` is a scratch BitVector of
length ≥ S that is all false on entry and exit.
"""
function _bernoulli_subset!(out::Vector{Int}, seen::BitVector, rng::AbstractRNG, S::Int, q::Real)
    empty!(out)
    M = _rbinom(rng, S, q)
    M == 0 && return out
    if M == S
        append!(out, 1:S)
        return out
    end
    for j in (S - M + 1):S
        t = rand(rng, 1:j)
        seen[t] && (t = j)
        seen[t] = true
        push!(out, t)
    end
    for t in out
        seen[t] = false
    end
    out
end
