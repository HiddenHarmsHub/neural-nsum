# HMC gold standard for the Poisson SBM NSUM (`SBMNSUM(count = :poisson)`).
#
# The SBM marginal is a finite mixture over each respondent's block, so it can
# be fitted exactly once the blocks are summed out:
#   p(y_i | d_i, ·) = Σ_b π_b Π_k Poisson(y_ik; d_i p̃_bk),
#   p̃_bk = λ φ_bk + (1 − λ) p_k,   φ_bk = p_k ω_bk / π_b   (uncapped, as in the simulator)
# with log d_i = μ_d + σ_d z_i. The nuisance parameters are sampled with exactly
# the simulator's priors: π ~ Dir(π_conc), ω_·k ~ Dir(ω_conc) (hidden) or
# Dir(ω_known_conc) (known, if known_structure), and λ ~ λ_dist. Up to a
# constant,
#   log p(y_i | d_i, ·) = r_i log d_i + logsumexp_b [log π_b + Σ_k y_ik log p̃_bk − d_i Σ_k p̃_bk],
# which costs O(n·B·K) per gradient.
#
# Block labels are exchangeable, so chains may sit in different label
# permutations. θ is invariant to that, so diagnostics are checked on θ only.
#
# Speed: the n × B mixture term is one primitive, `sbm_mixture_loglik`, with a
# hand-written reverse rule (a ChainRules rrule, plus a ReverseDiff
# instruction that refreshes its cache on every forward pass). Its
# logsumexp shift is internal to the primitive, so the tape has no
# value-dependent branches and can be compiled. Traced op by op it cost about
# 200 ms per gradient at n = 500 (26 ms compiled).

"""
    sbm_mixture_loglik(log_d, P, logπ, Y) -> Σ_i logsumexp_b A_ib

A = Y log.(P)' − d Σ_k P_bk + log π', with d = exp.(log_d) (n), P the B × K
rates per unit degree, and Y the n × K counts. The r_i log d_i and
−log y! terms are left out.
"""
function sbm_mixture_loglik(log_d::AbstractVector, P::AbstractMatrix, logπ::AbstractVector, Y::AbstractMatrix)
    ll, _ = _sbm_mix_forward(log_d, P, logπ, Y)
    ll
end

function _sbm_mix_forward(log_d, P, logπ, Y)
    d = exp.(log_d)
    S = vec(sum(P; dims = 2))
    A = Y * log.(P)' .- d * S' .+ logπ'
    m = maximum(A; dims = 2)
    E = exp.(A .- m)
    Z = sum(E; dims = 2)
    W = E ./ Z                                                    # n × B posterior block weights
    sum(m) + sum(log, Z), (d, S, W)
end

function ChainRulesCore.rrule(::typeof(sbm_mixture_loglik), log_d::AbstractVector, P::AbstractMatrix,
                              logπ::AbstractVector, Y::AbstractMatrix)
    ll, (d, S, W) = _sbm_mix_forward(log_d, P, logπ, Y)
    function pullback(Δ)
        Δ = ChainRulesCore.unthunk(Δ)
        ḡd = Δ .* (-d .* (W * S))                                  # ∂/∂log d_i
        ḡP = Δ .* ((W' * Y) ./ P .- (W' * d))                      # B × K
        ḡπ = Δ .* vec(sum(W; dims = 1))                             # ∂/∂log π_b
        ChainRulesCore.NoTangent(), ḡd, ḡP, ḡπ, ChainRulesCore.NoTangent()
    end
    ll, pullback
end

# ReverseDiff integration, written by hand. ReverseDiff's own @grad and
# @grad_from_chainrules keep the pullback from the recording pass, so on a
# compiled tape every later gradient would use stale block weights (checked:
# wrong gradients). Here the forward pass refreshes the cache on each run.
# P arrives as a Matrix{TrackedReal} (assembled with hcat from the Dirichlet
# blocks); log d and log π as TrackedArrays.
const _TrackedMat = Union{ReverseDiff.TrackedArray, AbstractMatrix{<:ReverseDiff.TrackedReal}}

function sbm_mixture_loglik(log_d::ReverseDiff.TrackedArray, P::_TrackedMat, logπ::ReverseDiff.TrackedArray, Y::AbstractMatrix)
    tp = ReverseDiff.tape(log_d, P, logπ)
    Pv = _rdval(P)
    ll, c = _sbm_mix_forward(_rdval(log_d), Pv, _rdval(logπ), Y)
    out = ReverseDiff.track(ll, tp)
    ReverseDiff.record!(tp, ReverseDiff.SpecialInstruction, sbm_mixture_loglik, (log_d, P, logπ, Y), out, Ref{Any}((c, Pv)))
    out
end

function ReverseDiff.special_forward_exec!(ins::ReverseDiff.SpecialInstruction{typeof(sbm_mixture_loglik)})
    log_d, P, logπ, Y = ins.input
    ReverseDiff.pull_value!(log_d); ReverseDiff.pull_value!(P); ReverseDiff.pull_value!(logπ)
    Pv = _rdval(P)
    ll, c = _sbm_mix_forward(_rdval(log_d), Pv, _rdval(logπ), Y)
    ins.cache[] = (c, Pv)
    ReverseDiff.value!(ins.output, ll)
    nothing
end

function ReverseDiff.special_reverse_exec!(ins::ReverseDiff.SpecialInstruction{typeof(sbm_mixture_loglik)})
    log_d, P, logπ, Y = ins.input
    ((d, S, W), Pv) = ins.cache[]
    Δ = ReverseDiff.deriv(ins.output)
    ReverseDiff.increment_deriv!(log_d, Δ .* (-d .* (W * S)))
    ReverseDiff.increment_deriv!(P, Δ .* ((W' * Y) ./ Pv .- (W' * d)))
    ReverseDiff.increment_deriv!(logπ, Δ .* vec(sum(W; dims = 1)))
    ReverseDiff.unseed!(ins.output)
    nothing
end

@model function sbm_poisson_nsum(Y, r, p_known, n, B, μ_prior, σ_prior, p_priors, p_scales,
                                 π_conc, ω_conc, ω_known_conc, known_structure, λ_dist, centred = true)
    Kk, Kh = length(p_known), length(p_priors)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    if centred                                                   # see hmc_standard.jl
        log_d ~ filldist(Normal(μ_d, σ_d), n)
    else
        z ~ filldist(Normal(), n)
        log_d = μ_d .+ σ_d .* z
    end
    π ~ Dirichlet(B, π_conc)
    ωh ~ filldist(Dirichlet(B, ω_conc), Kh)                       # B × Kh
    if known_structure
        ωk ~ filldist(Dirichlet(B, ω_known_conc), Kk)            # B × Kk
    else
        ωk = repeat(π, 1, Kk)                                      # φ_bk = p_k
    end
    λ ~ λ_dist
    p = vcat(p_known, exp.(logp_h))
    ω = hcat(ωk, ωh)
    p̃ = λ .* (p' .* ω ./ π) .+ (1 - λ) .* p'                       # B × K
    Turing.@addlogprob! sbm_mixture_loglik(log_d, p̃, log.(π), Y) + sum(r .* log_d)
    return logp_h
end

# ---- starting points: EM for the block mixture --------------------------------------------

"Initial value of the log-degree block: `log_d` (centred) or `z = (log_d − μ)/σ` (non-centred)."
_degree_init(centred::Bool, logd, μ, σ) = centred ? (log_d = logd,) : (z = (logd .- μ) ./ σ,)

_inside(dist, v; ε = 1e-3) = clamp(v, minimum(dist) + ε * (1 + abs(minimum(dist))), maximum(dist) - ε * (1 + abs(maximum(dist))))

function _onto_scale(logp, scale)
    scale === :p ? exp(logp) : scale === :log10p ? logp / log(10) : logp
end

"""
    sbm_em_inits(Y, p_known, Kh, model, prior; restarts = 50, iters = 300, rng) -> Vector{NamedTuple}

Starting points for the SBM sampler. Degrees are fixed at d̂_i = Σ_known y_ik / Σ p_known, and
the Poisson mixture with rates d̂_i P_bk is fitted by EM from `restarts` random soft
assignments. Each fit is mapped onto the model's parameters (π from the block weights,
p_k = Σ_b π_b P_bk, λ the smallest value that keeps every ω_bk ≥ 0 within the prior
range, ω_bk = π_b (P_bk/p_k − 1 + λ)/λ, log d from d̂), clipped inside the prior support.
Returned best EM log-likelihood first.
"""
function sbm_em_inits(Y::AbstractMatrix, p_known, Kh::Int, model, prior::NSUMPrior;
                      restarts::Int = 50, iters::Int = 300, rng = Random.default_rng(), centred::Bool = true)
    n, K = size(Y); Kk = K - Kh; B = model.B
    d = max.(vec(sum(view(Y, :, 1:Kk); dims = 2)) ./ sum(p_known), 1.0)
    pp, ps = _p_priors(prior)
    out = Tuple{Float64, NamedTuple}[]
    for _ in 1:restarts
        W = rand(rng, Dirichlet(B, 1.0), n)' |> collect                # n × B
        ll = -Inf
        P = zeros(B, K); π = zeros(B)
        for _ in 1:iters
            π .= max.(vec(mean(W; dims = 1)), 1e-6)
            P .= max.((W' * Y) ./ (W' * d), 1e-10)
            A = Y * log.(P)' .- d * vec(sum(P; dims = 2))' .+ log.(π)'
            m = maximum(A; dims = 2)
            E = exp.(A .- m); Z = sum(E; dims = 2)
            W .= E ./ Z
            llnew = sum(m) + sum(log, Z)
            abs(llnew - ll) < 1e-8 * abs(llnew) && (ll = llnew; break)
            ll = llnew
        end
        π ./= sum(π)
        p = vec(π' * P)                                                  # marginal rates
        R = P ./ p'
        λ = _inside(model.λ_dist, 1 - minimum(R) + 0.01)
        ω = max.(π .* (R .- (1 - λ)) ./ λ, 1e-4)
        ω ./= sum(ω; dims = 1)
        logd = log.(d)
        μ = _inside(prior.μ_d, mean(logd)); σ = _inside(prior.σ_d, std(logd))
        x = [_inside(pp[k], _onto_scale(log(p[Kk + k]), ps[k])) for k in 1:Kh]
        πc = max.(π, 1e-3); πc ./= sum(πc)
        init = merge((μ_d = μ, σ_d = σ, x = x), _degree_init(centred, logd, μ, σ),
                     (π = πc, ωh = ω[:, (Kk + 1):K], λ = λ))
        model.known_structure && (init = merge(init, (ωk = ω[:, 1:Kk],)))
        push!(out, (ll, init))
    end
    sort!(out; by = first, rev = true)
    last.(out)
end

"""
    fit_hmc_sbm(data, prior, model::SBMNSUM; n_warmup, n_samples, n_chains, target_accept, rng,
                n_explore = 8, explore_warmup = 300, explore_samples = 100, em_restarts = 50)
        -> (draws, chain, seconds)

The exact posterior of θ under `SBMNSUM(count = :poisson)`, with blocks summed out.

Mode search. The mixture posterior has local modes in which blocks collapse to near-empty
(π_b ≈ 0.01). They are separated from the dominant mode by hundreds of nats (seen: 190
nats against a within-chain sd of 27), so they carry no posterior mass, yet NUTS chains
started from the prior often stay in them, and several chains may share one. R̂ cannot
detect that, and exploration from the prior alone can miss the dominant mode entirely
(12 of 12 short chains did on one test data set). So the fit runs in two stages:
1. `n_explore` short chains (`explore_warmup` + `explore_samples`), started from the best
   EM solutions of the block mixture (`sbm_em_inits`, `em_restarts` random restarts).
2. The draw with the highest log joint, taken from the chain with the highest mean log
   joint, initialises all `n_chains` production chains.
The result is the posterior restricted to the dominant mode, which is the exact posterior
whenever the other modes are that far below it. R̂ and ESS on the production chains are
then within-mode diagnostics. `seconds` includes both stages.
"""
function fit_hmc_sbm(data::ARDData, prior::NSUMPrior, model; n_warmup::Int = 1000, n_samples::Int = 1000,
                     n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng(),
                     n_explore::Int = 8, explore_warmup::Int = 300, explore_samples::Int = 100,
                     em_restarts::Int = 50, centred::Bool = true)
    model.count === :poisson || error("the SBM gold standard is exact only for SBMNSUM(count = :poisson)")
    Y = Float64.(data.Y)
    r = vec(sum(Y; dims = 2))
    n = size(Y, 1); Kk = K_known(data.design); Kh = K_hidden(data.design); B = model.B
    pp, ps = _p_priors(prior)
    tm = sbm_poisson_nsum(Y, r, data.design.p_known, n, B, prior.μ_d, prior.σ_d, pp, ps,
                          model.π_conc, model.ω_conc, model.ω_known_conc, model.known_structure, model.λ_dist, centred)
    # stage 1: explore from the best EM solutions
    t0 = @elapsed inits = sbm_em_inits(Y, data.design.p_known, Kh, model, prior; restarts = em_restarts, rng, centred)
    starts = [DynamicPPL.InitFromParams(inits[mod1(c, length(inits))]) for c in 1:n_explore]
    ex, t1 = run_nuts(tm; n_warmup = explore_warmup, n_samples = explore_samples, n_chains = n_explore,
                      target_accept, rng, compile = true, initial_params = starts)
    lj = Array(ex[:, :logjoint, :])                                  # iter × chain
    cbest = argmax(vec(mean(lj; dims = 1)))
    ibest = argmax(lj[:, cbest])
    v(name) = ex[ibest, Symbol(name), cbest]
    vecof(nm, len) = [v("$nm[$i]") for i in 1:len]
    matof(nm, b, k) = [v("$nm[$i, $j]") for i in 1:b, j in 1:k]
    deg = centred ? (log_d = vecof("log_d", n),) : (z = vecof("z", n),)
    init = merge((μ_d = v("μ_d"), σ_d = v("σ_d"), x = vecof("x", Kh)), deg,
                 (π = vecof("π", B), ωh = matof("ωh", B, Kh), λ = v("λ")))
    model.known_structure && (init = merge(init, (ωk = matof("ωk", B, Kk),)))
    # stage 2: production chains from the dominant mode
    chain, t2 = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = true,
                         initial_params = fill(DynamicPPL.InitFromParams(init), n_chains))
    theta_draws(chain, prior), chain, t0 + t1 + t2
end
