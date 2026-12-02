# Exact MCMC for SeqRecallNSUM (the response-ladder gold standard): a two-block Gibbs sampler.
#   1. (regimes, true counts) | continuous: an exact joint draw per respondent by forward
#      filtering, backward sampling over the fatigue states (ffbs!, seqrecall_exact.jl).
#   2. continuous | (regimes, true counts): one NUTS transition (AdvancedHMC) on the
#      complete-data posterior, whose likelihood is the primitive below.
#   3. (optional, off by default) a degree–recall ridge move: Metropolis on the collapsed
#      posterior p(continuous | y), x and the regimes summed out (see sr_ridge_move!).
# Blocks 1–2 are exact conditionals and block 3 leaves p(continuous, x, r | y) invariant, so the
# chain targets the exact posterior.

# ---- complete-data log-likelihood given regimes and true counts ------------------------------

"""
    sr_complete_loglik(log_d, lλ, α, lq, β, sIv, g, Y, X, R, M, S, Gk, cid, t5, t10)

log p(y, r, x | continuous) for all cells, with g = [κ, γ, c₀, ζ, s_ε, h₅, h₁₀], lλ_k = log(p_k τ_k)
(K), sIv = s_I v (C × K), and per-respondent log d, α, logit q, β (n). `X`, `R` are the sampled
true counts and regimes, and `M`, `S` the fatigue state before each cell (all n × K, columns in
the data's population order); `Gk[k]` the unmodelled items asked before item k. Constants
(log x!, the binomial coefficient) are included, so values are comparable across draws.
"""
function sr_complete_loglik(log_d, lλ, α, lq, β, sIv, g, Y, X, R, M, S, Gk, cid, t5, t10)
    κ, γ, c0, ζ, sε, h5, h10 = g[1], g[2], g[3], g[4], g[5], g[6], g[7]
    T = promote_type(eltype(log_d), eltype(lλ), eltype(α), eltype(lq), eltype(β), eltype(sIv), eltype(g))
    ll = zero(T)
    n, K = size(Y)
    @inbounds for k in 1:K, i in 1:n
        x = X[i, k]; y = Y[i, k]; c = cid[i]
        η = log_d[i] + lλ[k]
        ll += x * η - exp(η) - loggamma(x + 1.0)
        F = c0 * (M[i, k] + Gk[k]) + S[i, k]
        t = α[i] - κ * log1p(x) - γ * log1p(F)
        if R[i, k]
            ll += _loglogistic(t) + _logbinom(y, x, lq[i] + sIv[c, k])
        else
            ll += _loglogistic_neg(t)
            x > 0 && (ll += log(heap_prob(y, ζ * log(x) + β[i] + sIv[c, k], sε; h5, h10, t5, t10)))
        end
    end
    ll
end

struct SRComplete <: RDPrimitive end
prim_forward(::SRComplete, (log_d, lλ, α, lq, β, sIv, g), cs) = sr_complete_loglik(log_d, lλ, α, lq, β, sIv, g, cs...)
function prim_grads(::SRComplete, (log_d, lλ, α, lq, β, sIv, g), (Y, X, R, M, S, Gk, cid, t5, t10))
    κ, γ, c0, ζ, sε, h5, h10 = g
    gd = zero(log_d); gλ = zero(lλ); gα = zero(α); gq = zero(lq); gβ = zero(β); gv = zero(sIv); gg = zeros(7)
    n, K = size(Y)
    @inbounds for k in 1:K, i in 1:n
        x = X[i, k]; y = Y[i, k]; c = cid[i]
        r = x - exp(log_d[i] + lλ[k])
        gd[i] += r; gλ[k] += r
        Fm = M[i, k] + Gk[k]
        F = c0 * Fm + S[i, k]
        t = α[i] - κ * log1p(x) - γ * log1p(F)
        gt = R[i, k] ? 1 / (1 + exp(t)) : -1 / (1 + exp(-t))          # ∂ log σ(±t) / ∂t
        gα[i] += gt; gg[1] -= gt * log1p(x); gg[2] -= gt * log1p(F); gg[3] -= gt * γ * Fm / (1 + F)
        if R[i, k]
            u = y - x / (1 + exp(-(lq[i] + sIv[c, k])))                 # ∂ log Bin / ∂ logit q
            gq[i] += u; gv[c, k] += u
        elseif x > 0
            P, dm, ds, dh5, dh10 = heap_prob_grad(y, ζ * log(x) + β[i] + sIv[c, k], sε; h5, h10, t5, t10)
            gβ[i] += dm / P; gv[c, k] += dm / P
            gg[4] += dm / P * log(x); gg[5] += ds / P; gg[6] += dh5 / P; gg[7] += dh10 / P
        end
    end
    (gd, gλ, gα, gq, gβ, gv, gg)
end
sr_complete_loglik(log_d::_RDArr, lλ::_RDArr, α::_RDArr, lq::_RDArr, β::_RDArr, sIv::_RDArr, g::_RDArr, cs...) =
    rd_call(SRComplete(), (log_d, lλ, α, lq, β, sIv, g), cs)

# ---- parameterisation -------------------------------------------------------------------------
#
# Globals (one each, on their prior's own scale): μ_d, σ_d, x_1..x_Kh (the hidden prevalences,
# as in every baseline), then the SeqRecallNSUM nuisance parameters mq, κq, α₀, s_α, κ, γ, c₀,
# β₀, s_β, ζ, s_ε, h₅, h₁₀, s_I, ψ, s_τ, and the hidden visibility shift h (none if Dirac, one
# if shared, Kh if a per-population vector). Blocks: log d_i (centred, N(μ_d, σ_d)), logit q_i
# (centred, Beta(mq κq, (1 − mq) κq)), e_i and f_i (α_i = α₀ + s_α e_i, β_i = β₀ + s_β f_i), the
# cluster × item effects v (C × K), and the visibility scatter e_k (K, or K′ when h is a vector:
# then the hidden populations have no scatter, as in the simulator).

const SR_NUISANCE = (:mq, :κq, :α0, :sα, :κ, :γ, :c0, :β0, :sβ, :ζ, :sε, :h5, :h10, :sI, :ψ, :sτ)

struct SRSpec
    gnames::Vector{String}
    gdists::Vector{UnivariateDistribution}
    n::Int; K::Int; Kk::Int; Kh::Int; C::Int
    hmode::Symbol                 # :fixed, :shared or :vector
    hfixed::Float64
    lpref::Float64                # log p_ref (reference_prevalence returns p_ref itself)
    p_known::Vector{Float64}
    pscales::Vector{Symbol}
    order::Vector{Int}            # answer order (columns)
    Ganswer::Vector{Int}          # unmodelled items before each item, in answer order
    Gk::Vector{Int}               # the same, by column
    cid::Vector{Int}
    t5::Float64; t10::Float64
    nev::Int
    off::NamedTuple
end

function SRSpec(design::ARDDesign, prior::NSUMPrior, model::SeqRecallNSUM)
    Kk, Kh = K_known(design), K_hidden(design); K = Kk + Kh
    pp, ps = _p_priors(prior)
    gnames = vcat(["μ_d", "σ_d"], ["x[$k]" for k in 1:Kh], [string(s) for s in SR_NUISANCE])
    gdists = UnivariateDistribution[prior.μ_d, prior.σ_d, pp...,
                                    (getfield(model, Symbol(s, "_dist")) for s in SR_NUISANCE)...]
    hd = model.hidden_shift_dist
    hmode, hfixed = if hd isa Dirac
        :fixed, Float64(hd.value)
    elseif hd isa UnivariateDistribution
        push!(gnames, "h"); push!(gdists, hd); :shared, 0.0
    else
        append!(gnames, ["h[$k]" for k in 1:Kh]); append!(gdists, hd); :vector, 0.0
    end
    order, gaps = answer_order(design)
    Ganswer = cumsum(gaps)
    Gk = zeros(Int, K); Gk[order] .= Ganswer
    cid, sizes = cluster_index(design)
    C = length(sizes); n = design.n
    nev = hmode === :vector ? Kk : K
    ng = length(gnames)
    lens = (ld = n, lq = n, e = n, f = n, v = C * K, ev = nev)
    starts = cumsum((ng, values(lens)...))
    off = NamedTuple{keys(lens)}(Tuple((starts[j] + 1):starts[j + 1] for j in 1:length(lens)))
    SRSpec(gnames, gdists, n, K, Kk, Kh, C, hmode, hfixed, log(reference_prevalence(design)), design.p_known, ps,
           order, Ganswer, Gk, cid, model.t5, model.t10, nev, off)
end
sr_dim(sp::SRSpec) = last(sp.off.ev)

# a global's value and its log prior + log Jacobian, from the unconstrained u
_σ(u) = 1 / (1 + exp(-u))
_logσ(u) = -log1p(exp(-u))
function _trlp(d::Uniform, u)
    (d.a + (d.b - d.a) * _σ(u), _logσ(u) + _logσ(-u))
end
_trlp(d::Normal, u) = (u, -0.5 * ((u - d.μ) / d.σ)^2 - log(d.σ) - 0.5 * log(2π))
function _trlp(d::Beta, u)
    (_σ(u), d.α * _logσ(u) + d.β * _logσ(-u) - (loggamma(d.α) + loggamma(d.β) - loggamma(d.α + d.β)))
end
_trlp(d, u) = error("SeqRecall exact sampler: no transform for prior $(typeof(d)) (add a _trlp method)")
_untr(d::Uniform, x) = (p = (x - d.a) / (d.b - d.a); log(p / (1 - p)))
_untr(d::Normal, x) = x
_untr(d::Beta, x) = log(x / (1 - x))

"""
    sr_params(sp, u) -> (logprior, log_d, lλ, α, lq, β, sIv, g7, globals)

Everything the likelihood needs, from the unconstrained vector u (generic: plain or tracked).
"""
function sr_params(sp::SRSpec, u)
    ng = length(sp.gnames)
    tl = [_trlp(sp.gdists[j], u[j]) for j in 1:ng]
    gv = first.(tl); lp = sum(last.(tl))
    μd, σd = gv[1], gv[2]
    xh = gv[3:(2 + sp.Kh)]
    o = 2 + sp.Kh
    mq, κq, α0, sα, κ, γ, c0, β0, sβ, ζ, sε, h5, h10, sI, ψ, sτ = gv[(o + 1):(o + 16)]
    hk(k) = sp.hmode === :fixed ? sp.hfixed : sp.hmode === :shared ? gv[o + 17] : gv[o + 16 + k]
    log_d = u[sp.off.ld]; lq = u[sp.off.lq]; e = u[sp.off.e]; f = u[sp.off.f]
    v = reshape(u[sp.off.v], sp.C, sp.K); ev = u[sp.off.ev]
    n = sp.n
    lp += -n * log(σd) - sum(abs2, log_d .- μd) / (2 * σd^2)
    a = mq * κq; b = (1 - mq) * κq
    lp += sum(a .* _logσ.(lq) .+ b .* _logσ.(-lq)) - n * (loggamma(a) + loggamma(b) - loggamma(a + b))
    lp += -(sum(abs2, e) + sum(abs2, f) + sum(abs2, v) + sum(abs2, ev)) / 2
    α = α0 .+ sα .* e
    β = β0 .+ sβ .* f
    logp_h = _logp(xh, sp.pscales)
    lλ = [begin
              lpk = k <= sp.Kk ? log(sp.p_known[k]) : logp_h[k - sp.Kk]
              evk = k <= sp.nev ? ev[k] : zero(lpk)
              lpk - ψ * (lpk - sp.lpref) + sτ * evk + (k > sp.Kk ? hk(k - sp.Kk) : zero(lpk))
          end for k in 1:sp.K]
    sIv = sI .* v
    g7 = [κ, γ, c0, ζ, sε, h5, h10]
    (lp, log_d, lλ, α, lq, β, sIv, g7, gv)
end

# ---- the two Gibbs blocks ------------------------------------------------------------------------

mutable struct SRState
    Y::Matrix{Int}
    X::Matrix{Int}; R::BitMatrix; M::Matrix{Int}; S::Matrix{Int}
    Yord::Vector{Vector{Int}}
    Rr::BitVector; Xr::Vector{Int}; Mr::Vector{Int}; Sr::Vector{Int}
end
function SRState(Y, sp::SRSpec)
    n, K = size(Y)
    SRState(Y, zeros(Int, n, K), falses(n, K), zeros(Int, n, K), zeros(Int, n, K),
            [Y[i, sp.order] for i in 1:n], falses(K), zeros(Int, K), zeros(Int, K), zeros(Int, K))
end
sr_consts(st::SRState, sp::SRSpec) = (st.Y, st.X, st.R, st.M, st.S, sp.Gk, sp.cid, sp.t5, sp.t10)

"Block 1: an exact draw of every respondent's regimes and true counts. Returns log p(y | continuous)."
function sr_ffbs_sweep!(rng, st::SRState, sp::SRSpec, u::Vector{Float64})
    _, log_d, lλ, α, lq, β, sIv, g7, _ = sr_params(sp, u)
    κ, γ, c0, ζ, sε, h5, h10 = g7
    ll = 0.0
    for i in 1:sp.n
        c = sp.cid[i]
        cells = [(exp(log_d[i] + lλ[k]), lq[i] + sIv[c, k], β[i] + sIv[c, k]) for k in sp.order]
        rp = (α[i], κ, γ, ζ, sε, h5, h10, sp.t5, sp.t10)
        ll += ffbs!(rng, st.Rr, st.Xr, st.Mr, st.Sr, st.Yord[i], sp.Ganswer, c0, cells, rp)
        for (j, k) in enumerate(sp.order)
            st.R[i, k] = st.Rr[j]; st.X[i, k] = st.Xr[j]; st.M[i, k] = st.Mr[j]; st.S[i, k] = st.Sr[j]
        end
    end
    ll
end

"Initial unconstrained values: globals at their prior midpoints, degrees and prevalences from Killworth estimates."
function sr_init(rng, sp::SRSpec, Y; jitter = 0.3)
    u = zeros(sr_dim(sp))
    for j in eachindex(sp.gnames)
        d = sp.gdists[j]
        u[j] = (d isa Normal ? mean(d) : 0.0) + jitter * randn(rng)
    end
    dhat = (vec(sum(Y[:, 1:sp.Kk]; dims = 2)) .+ 0.5) ./ sum(sp.p_known)
    clampin(d, x) = clamp(x, quantile(d, 0.02), quantile(d, 0.98))
    u[1] = _untr(sp.gdists[1], clampin(sp.gdists[1], mean(log.(dhat))))
    u[2] = _untr(sp.gdists[2], clampin(sp.gdists[2], std(log.(dhat))))
    for k in 1:sp.Kh
        phat = (sum(Y[:, sp.Kk + k]) + 0.5) / sum(dhat)
        xk = sp.pscales[k] === :p ? phat : sp.pscales[k] === :log10p ? log10(phat) : log(phat)
        u[2 + k] = _untr(sp.gdists[2 + k], clampin(sp.gdists[2 + k], xk))
    end
    u[sp.off.ld] .= log.(dhat) .+ 0.1 .* randn(rng, sp.n)
    u
end

# ---- the sampler ----------------------------------------------------------------------------------

"""
    SRSampler(rng, sp, Y, u0; target_accept)

One chain's machinery: the latent state (regimes, true counts), the compiled gradient tape of the
complete-data log posterior, and the AdvancedHMC Hamiltonian, kernel and adaptor. `st.Y` may be
replaced in place (with `sr_set_data!`), which the Geweke test does.
"""
mutable struct SRSampler
    sp::SRSpec; st::SRState
    ham::Any; kern::Any; adaptor::Any
    prop::SRState                 # the ridge move's proposal latents
    ridge::Bool; ridge_logs::Float64; ridge_acc::Bool
end

function SRSampler(rng, sp::SRSpec, Y, u0::Vector{Float64}; target_accept::Float64 = 0.8, ridge::Bool = false)
    st = SRState(Y, sp)
    sr_ffbs_sweep!(rng, st, sp, u0)
    consts = sr_consts(st, sp)
    L(w) = (q = sr_params(sp, w); q[1] + sr_complete_loglik(q[2], q[3], q[4], q[5], q[6], q[7], q[8], consts...))
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(L, u0))
    res = ReverseDiff.DiffResults.GradientResult(u0)
    ℓπ(w) = (ReverseDiff.gradient!(res, tape, w); ReverseDiff.DiffResults.value(res))
    ∂ℓπ(w) = (ReverseDiff.gradient!(res, tape, w); (ReverseDiff.DiffResults.value(res), copy(ReverseDiff.DiffResults.gradient(res))))
    metric = AdvancedHMC.DiagEuclideanMetric(length(u0))
    ham = AdvancedHMC.Hamiltonian(metric, ℓπ, ∂ℓπ)
    integ = AdvancedHMC.Leapfrog(AdvancedHMC.find_good_stepsize(rng, ham, u0))
    kern = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(integ, AdvancedHMC.GeneralisedNoUTurn()))
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(target_accept, integ))
    SRSampler(sp, st, ham, kern, adaptor, SRState(Y, sp), ridge, log(0.05), false)
end

function sr_set_data!(S::SRSampler, Y)
    for st in (S.st, S.prop)
        st.Y .= Y
        for i in 1:S.sp.n
            st.Yord[i] .= Y[i, S.sp.order]
        end
    end
    S
end

# ---- block 3: the degree–recall ridge move ----------------------------------------------------------
#
# Under SeqRecallNSUM an enumerated count is roughly Poisson(d p τ q): the known populations fix
# the product of degree and recall far better than either. Given the true counts x, though, d is
# pinned by x ~ Poisson(d p τ), so the Gibbs blocks can move along the d–q ridge only a little
# per iteration: on pc_seqrecall_sub150 test set 1, μ_d reached R̂ 1.72 after 4.6 h while every
# prevalence had R̂ ≈ 1.00. This move travels along the ridge with x summed out.
#
# Off by default. It is accepted ~31% of the time and lowers μ_d's R̂ (1.78 → 1.40 in a short
# run) at 1.7× the cost, but the ridge also runs through κ (corr −0.89 with μ_d), β₀ and ζ, so
# every global still mixed at ESS ≈ 10. The gold standard is therefore used for the hidden
# prevalences only, which mix well without it (hmc_diagnostics_ok(…; hidden_only = true)).
#
# Proposal (δ ~ N(0, s²), so it is its own reverse with −δ): μ_d and every log d_i shift by +δ;
# every logit q_i and logit(mq) by −δ (keeps d q about fixed for small q); α₀ by +κδ (the regime
# switch depends on κ log(1 + x)); β₀ by −ζδ (an estimate is about x^ζ e^β). Accepted with the
# exact marginal posterior (forward recursion) and the Jacobian of the maps on the transformed
# globals. The proposal's FFBS sweep both evaluates that marginal and draws the latents at the
# proposed state, so on acceptance they are exact draws given it; on rejection the current
# latents (exact given the current state) stay.

_logtrd(d::Uniform, u) = _logσ(u) + _logσ(-u) + log(d.b - d.a)   # log |d tr / du|
_logtrd(::Normal, u) = 0.0
_logtrd(::Beta, u) = _logσ(u) + _logσ(-u)
_interior(d::Uniform, y) = d.a < y < d.b
_interior(::Normal, y) = isfinite(y)
_interior(::Beta, y) = 0 < y < 1

"""
Apply x ↦ f(x) to global j of `v` on its natural scale. Returns log |∂u′/∂u| (the transform
Jacobians and log f′(x)), or `nothing` if f(x) leaves the prior's support.
"""
function _map_global!(v, sp::SRSpec, j::Int, f, logdf)
    d = sp.gdists[j]
    x = first(_trlp(d, v[j])); y = f(x)
    _interior(d, y) || return nothing
    u0 = v[j]; v[j] = _untr(d, y)
    _logtrd(d, u0) - _logtrd(d, v[j]) + logdf(x)
end

"""
    sr_ridge_move!(rng, S, u, lpost) -> (u, lpost, ll, accepted)

One Metropolis step along the degree–recall ridge from `u`, whose exact log posterior is
`lpost`. On acceptance the proposal's latents are copied into `S.st` in place: the compiled
NUTS tape holds references to `S.st`'s arrays, so they must not be swapped.
"""
function sr_ridge_move!(rng, S::SRSampler, u::Vector{Float64}, lpost::Float64)
    sp = S.sp; o = 2 + sp.Kh                       # globals: μ_d, σ_d, x…, then SR_NUISANCE
    jmq, jα0, jκ, jβ0, jζ = o + 1, o + 3, o + 5, o + 8, o + 10
    δ = exp(S.ridge_logs) * randn(rng)
    κ = first(_trlp(sp.gdists[jκ], u[jκ])); ζ = first(_trlp(sp.gdists[jζ], u[jζ]))
    v = copy(u)
    logJ = 0.0
    for (j, f, ldf) in ((1, x -> x + δ, x -> 0.0),
                        (jα0, x -> x + κ * δ, x -> 0.0),
                        (jβ0, x -> x - ζ * δ, x -> 0.0),
                        (jmq, x -> _σ(log(x / (1 - x)) - δ),
                              x -> (y = _σ(log(x / (1 - x)) - δ); log(y * (1 - y)) - log(x * (1 - x)))))
        lj = _map_global!(v, sp, j, f, ldf)
        lj === nothing && return u, lpost, NaN, false
        logJ += lj
    end
    v[sp.off.ld] .+= δ
    v[sp.off.lq] .-= δ
    llv = sr_ffbs_sweep!(rng, S.prop, sp, v)
    lpv = llv + sr_params(sp, v)[1]
    if log(rand(rng)) < lpv - lpost + logJ
        S.st.X .= S.prop.X; S.st.R .= S.prop.R; S.st.M .= S.prop.M; S.st.S .= S.prop.S
        return v, lpv, llv, true
    end
    u, lpost, NaN, false
end

"""
    sr_step!(rng, S, u; it = 0, n_adapts = 0) -> (u_new, stat, loglik, logpost)

One Gibbs iteration: FFBS at u, the ridge move (if `S.ridge`; its acceptance is in
`S.ridge_acc`), then one NUTS transition. `loglik` = log p(y | u) and `logpost` = that + the log
prior of u, both at the state the NUTS transition starts from. Adapts the
step size and mass matrix while it ≤ n_adapts.
"""
function sr_step!(rng, S::SRSampler, u::Vector{Float64}; it::Int = 0, n_adapts::Int = 0)
    ll = sr_ffbs_sweep!(rng, S.st, S.sp, u)
    lpost = ll + sr_params(S.sp, u)[1]
    acc = false
    if S.ridge
        u, lpost, llv, acc = sr_ridge_move!(rng, S, u, lpost)
        acc && (ll = llv)
        if it >= 1 && it <= n_adapts                  # Robbins–Monro on log s, towards 30% acceptance
            S.ridge_logs = clamp(S.ridge_logs + (acc - 0.3) / sqrt(it), log(1e-3), log(2.0))
        end
    end
    S.ridge_acc = acc
    z = AdvancedHMC.phasepoint(rng, u, S.ham)
    t = AdvancedHMC.transition(rng, S.ham, S.kern, z)
    ts = AdvancedHMC.stat(t)
    if it >= 1 && it <= n_adapts
        S.ham, S.kern, _ = AdvancedHMC.adapt!(S.ham, S.kern, S.adaptor, it, n_adapts, t.z.θ, ts.acceptance_rate)
    end
    t.z.θ, ts, ll, lpost
end

"""
    sr_gibbs_chain(rng, sp, Y; n_warmup, n_samples, target_accept, u0 = nothing, ridge = false) -> (draws, stats, u_final)

One chain. `draws` is n_samples × (globals…, loglik, logpost), each row the state at which that
iteration's FFBS ran; `stats` holds tree depth, divergences, step size, leapfrog steps and whether the ridge move
was accepted.
"""
function sr_gibbs_chain(rng, sp::SRSpec, Y; n_warmup::Int, n_samples::Int, target_accept::Float64,
                        u0 = nothing, ridge::Bool = false)
    u = u0 === nothing ? sr_init(rng, sp, Y) : copy(u0)
    S = SRSampler(rng, sp, Y, u; target_accept, ridge)
    ng = length(sp.gnames)
    draws = zeros(n_samples, ng + 2)
    stats = zeros(n_samples, 5)
    for it in 1:(n_warmup + n_samples)
        unew, ts, ll, lpost = sr_step!(rng, S, u; it, n_adapts = n_warmup)
        if it > n_warmup
            j = it - n_warmup
            draws[j, 1:ng] .= sr_params(sp, u)[9]
            draws[j, ng + 1] = ll; draws[j, ng + 2] = lpost
            stats[j, :] .= (ts.tree_depth, ts.numerical_error, ts.step_size, ts.n_steps, S.ridge_acc)
        end
        u = unew
    end
    draws, stats, u
end

"Dispersed starting values: nuisance globals drawn from their priors, the rest as in sr_init."
function sr_init_dispersed(rng, sp::SRSpec, Y)
    u = sr_init(rng, sp, Y; jitter = 0.0)
    for j in (3 + sp.Kh):length(sp.gnames)
        u[j] = _untr(sp.gdists[j], rand(rng, sp.gdists[j]))
    end
    u
end

"""
    sr_logpost(sp, Y, u) -> log p(continuous | y) + const

The exact log posterior density of the continuous block (unconstrained, with Jacobians): the
prior plus the forward-recursion marginal likelihood. Comparable across chains and modes.
"""
function sr_logpost(sp::SRSpec, Y, u::Vector{Float64})
    lp, log_d, lλ, α, lq, β, sIv, g7, _ = sr_params(sp, u)
    κ, γ, c0, ζ, sε, h5, h10 = g7
    for i in 1:sp.n
        c = sp.cid[i]
        cells = [(exp(log_d[i] + lλ[k]), lq[i] + sIv[c, k], β[i] + sIv[c, k]) for k in sp.order]
        lp += respondent_loglik(Y[i, sp.order], sp.Ganswer, c0, cells, (α[i], κ, γ, ζ, sε, h5, h10, sp.t5, sp.t10))
    end
    lp
end

"""
    fit_seqrecall_exact(data, prior, model::SeqRecallNSUM; n_warmup, n_samples, n_chains, target_accept, rng,
                        n_explore = 8, explore_warmup = 300, explore_samples = 100, ridge = false) -> (draws, chain, seconds)

Exact posterior of θ under SeqRecallNSUM by two-block Gibbs (FFBS + NUTS), with chains on
separate threads. The chain also holds every nuisance global, the marginal log-likelihood and
the exact log posterior of the continuous block.

Mode search. The posterior can have well-separated modes: for example "counts are mostly
under-reported estimates with near-perfect recall" against "enumeration with partial recall"
(seen: 65 nats apart in marginal log-likelihood, with two of four chains stuck in the worse
one). So, as for the SBM, `n_explore` chains start from dispersed prior draws of the nuisance
globals; the final state of the chain with the highest mean exact log posterior over its last
`explore_samples` iterations initialises all production chains. R̂ and ESS are then within-mode
diagnostics. `seconds` includes both stages.
"""
function fit_seqrecall_exact(data::ARDData, prior::NSUMPrior, model::SeqRecallNSUM; n_warmup::Int = 1000,
                             n_samples::Int = 1000, n_chains::Int = 4, target_accept::Float64 = 0.8,
                             rng = Random.default_rng(), n_explore::Int = 8, explore_warmup::Int = 300,
                             explore_samples::Int = 100, ridge::Bool = false)
    sp = SRSpec(data.design, prior, model)
    ng = length(sp.gnames)
    t1 = @elapsed begin
        seeds = rand(rng, UInt64, n_explore)
        ex = fetch.([Threads.@spawn begin
                         r = Xoshiro(seeds[c])
                         sr_gibbs_chain(r, sp, data.Y; n_warmup = explore_warmup, n_samples = explore_samples,
                                        target_accept, u0 = sr_init_dispersed(r, sp, data.Y), ridge)
                     end for c in 1:n_explore])
    end
    best = argmax([mean(o[1][:, ng + 2]) for o in ex])
    u0 = ex[best][3]
    seeds = rand(rng, UInt64, n_chains)
    t2 = @elapsed outs = fetch.([Threads.@spawn sr_gibbs_chain(Xoshiro(seeds[c]), sp, data.Y; n_warmup, n_samples,
                                                                target_accept, u0, ridge) for c in 1:n_chains])
    vals = cat([hcat(o[1], o[2]) for o in outs]...; dims = 3)
    internals = ["loglik", "logpost", "tree_depth", "numerical_error", "step_size", "n_steps", "ridge_accept"]
    chain = MCMCChains.Chains(vals, Symbol.(vcat(sp.gnames, internals)), Dict(:internals => Symbol.(internals)))
    theta_draws(chain, prior), chain, t1 + t2
end
