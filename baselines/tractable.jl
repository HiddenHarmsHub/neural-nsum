# Tractable competitors: the best likelihood-based approximations a reviewer would
# propose for the two intractable simulators. They are fitted with NUTS and give
# draws of the same θ = [μ_d, σ_d, log p_k], so they go through the same coverage
# code as the neural estimators.
#
# cluster_re    (vs ClusteredNSUM) Cluster random-effects NSUM:
#                 y_ik ~ Poisson(d_i p_k exp(u_ck − Var(u_ck)/2)),  u_ck = s_k (v_ck − v̄_c),
#                 v_ck ~ N(0, 1),  s_k ~ Exp(mean 0.5).
#               The variance term keeps E[exp(u)] = 1, so p_k remains the marginal prevalence.
#               v is centred across items within each cluster: a shift common to all of a
#               cluster's items is not identified separately from that cluster's degree
#               level, so centring gives the cluster level to degree, as ρ_d does in
#               ClusteredNSUM. Degrees are centred (log d_i ~ N(μ_d, σ_d)): each d_i is well
#               identified by its 26 counts, and the non-centred form mixed slowly on μ_d,
#               σ_d and the high-degree z_i (R̂ 1.015, ESS 367 → R̂ 1.004, ESS 647).
#               Fitted through cluster sufficient statistics (cluster column totals and cluster
#               degree sums). It captures cluster-level over-dispersion, but not the
#               discrete "same few people" structure of shared pools.
# concave_heap  (vs SeqRecallNSUM) Overdispersed NSUM with a concave reporting curve, and
#               heaping treated as interval censoring (Heitjan & Rubin 1990):
#                 y_ik ~ NegBin(mean μ_ik, size r_k),
#                 log μ_ik = log d_i + log p_ref + b (log p_k − log p_ref),
#               with p_ref the geometric mean of the known prevalences: the curve is unbiased at
#               p_ref, the same normalisation as SeqRecallNSUM's visibility. A response that is a
#               multiple of 10 and ≥ 10 is treated as the interval [y − 5, y + 4]; a multiple of 5
#               and ≥ 5 as [y − 2, y + 2]; everything else as exact. Priors: b ~ U(0, 1.5),
#               log r_k ~ N(log 3, 1). It handles concavity, over-dispersion and heaping, but not
#               the regime switching, fatigue or interviewer effects.

# ---- cluster random effects ------------------------------------------------------------

@model function cluster_re_nsum(r, Ycl, M, p_known, n, C, μ_prior, σ_prior, p_priors, p_scales)
    K = size(Ycl, 2)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    log_d ~ filldist(Normal(μ_d, σ_d), n)              # centred: each d_i is well identified by its 26 counts
    s ~ filldist(Exponential(0.5), K)
    v ~ filldist(Normal(), C, K)                       # non-centred: u_ck = s_k v_ck
    logp = vcat(log.(p_known), logp_h)
    D = M * exp.(log_d)                                # C: sum of degrees per cluster
    vc = v .- mean(v; dims = 2)                        # centred across items: Var = 1 − 1/K
    η = logp' .+ vc .* s' .- (1 - 1 / K) .* (s .^ 2)' ./ 2   # C × K log rate per unit degree
    Turing.@addlogprob! sum(r .* log_d) + sum(Ycl .* η) - sum(exp.(η) .* D)
    return logp_h
end

"""
    fit_cluster_re(data, prior; n_warmup, n_samples, n_chains, target_accept, rng) -> (draws, chain, seconds)
"""
function fit_cluster_re(data::ARDData, prior::NSUMPrior, model = nothing; n_warmup::Int = 1000, n_samples::Int = 1000,
                        n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng())
    Y = Float64.(data.Y)
    n = size(Y, 1)
    cid, sizes = cluster_index(data.design)
    C = length(sizes)
    M = zeros(C, n)
    for i in 1:n
        M[cid[i], i] = 1.0
    end
    Ycl = M * Y                                        # C × K cluster column totals
    pp, ps = _p_priors(prior)
    tm = cluster_re_nsum(vec(sum(Y; dims = 2)), Ycl, M, data.design.p_known, n, C, prior.μ_d, prior.σ_d, pp, ps)
    chain, t = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = true)
    theta_draws(chain, prior), chain, t
end

# ---- concave reporting curve + heaping as interval censoring --------------------------------

# NegBin(mean μ, size r) log-pmf
_nb_logpmf(y, μ, r) = loggamma(y + r) - loggamma(r) - loggamma(y + 1) + r * log(r / (r + μ)) + y * log(μ / (r + μ))
_nb_dμ(y, μ, r) = y / μ - (y + r) / (r + μ)
_nb_dr(y, μ, r) = digamma(y + r) - digamma(r) + log(r / (r + μ)) + (μ - y) / (r + μ)

# NegBin likelihood primitives with analytic gradients. Traced cell by cell, loggamma cost
# about 35 ms per gradient at n = 500 (zheng_od); see RDPrimitive in common.jl.

"""
    nb_loglik(y, μ, r) = Σ NegBin log-pmf(y; mean μ, size r), elementwise over equal-shaped arrays.
"""
nb_loglik(y, μ, r) = sum(_nb_logpmf.(y, μ, r))
struct NBSum <: RDPrimitive end
prim_forward(::NBSum, (μ, r), (y,)) = sum(_nb_logpmf.(y, μ, r))
prim_grads(::NBSum, (μ, r), (y,)) = (_nb_dμ.(y, μ, r), _nb_dr.(y, μ, r))
nb_loglik(y, μ::_RDArr, r::_RDArr) = rd_call(NBSum(), (μ, r), (y,))
nb_loglik(y, μ::_RDArr, r::AbstractArray) = rd_call(NBSum(), (μ, r), (y,))
nb_loglik(y, μ::AbstractArray, r::_RDArr) = rd_call(NBSum(), (μ, r), (y,))

"""
    nb_interval_loglik(lo, w, μ, r) = Σ_j log Σ_{v=0}^{w−1} NegBin pmf(lo_j + v; μ_j, r_j)
"""
function nb_interval_loglik(lo, w, μ, r)
    L = _nb_logpmf.(lo .+ (0:(w - 1))', μ, r)
    m = maximum(L; dims = 2)
    sum(m) + sum(log.(sum(exp.(L .- m); dims = 2)))
end
struct NBInterval <: RDPrimitive end
prim_forward(::NBInterval, (μ, r), (lo, w)) = nb_interval_loglik(lo, w, μ, r)
function prim_grads(::NBInterval, (μ, r), (lo, w))
    V = lo .+ (0:(w - 1))'
    L = _nb_logpmf.(V, μ, r)
    W = exp.(L .- maximum(L; dims = 2)); W ./= sum(W; dims = 2)          # weights within each interval
    (vec(sum(W .* _nb_dμ.(V, μ, r); dims = 2)), vec(sum(W .* _nb_dr.(V, μ, r); dims = 2)))
end
nb_interval_loglik(lo, w, μ::_RDArr, r::_RDArr) = rd_call(NBInterval(), (μ, r), (lo, w))

"""
    heaping_intervals(Y) -> (exact, h5, h10)

Splits the cells of `Y` into exact cells and the two heaping intervals:
- `exact` is (i, k, y)
- `h5` is (i, k, lo) with values lo:lo+4, from y % 5 == 0, 5 ≤ y, y % 10 != 0
- `h10` is (i, k, lo) with values lo:lo+9, from y % 10 == 0, y ≥ 10
"""
function heaping_intervals(Y::AbstractMatrix{<:Integer})
    ex = (Int[], Int[], Int[]); h5 = (Int[], Int[], Int[]); h10 = (Int[], Int[], Int[])
    for k in axes(Y, 2), i in axes(Y, 1)
        y = Y[i, k]
        if y >= 10 && y % 10 == 0
            push!(h10[1], i); push!(h10[2], k); push!(h10[3], y - 5)
        elseif y >= 5 && y % 5 == 0
            push!(h5[1], i); push!(h5[2], k); push!(h5[3], y - 2)
        else
            push!(ex[1], i); push!(ex[2], k); push!(ex[3], y)
        end
    end
    ex, h5, h10
end

@model function concave_heap_nsum(ex, h5, h10, p_known, n, μ_prior, σ_prior, p_priors, p_scales)
    Kk, Kh = length(p_known), length(p_priors)
    K = Kk + Kh
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    z ~ filldist(Normal(), n)
    b ~ Uniform(0.0, 1.5)
    logr ~ filldist(Normal(log(3.0), 1.0), K)
    lpref = mean(log.(p_known))
    logp = vcat(log.(p_known), logp_h)
    log_d = μ_d .+ σ_d .* z
    rk = exp.(logr)
    curve = lpref .+ b .* (logp .- lpref)               # K
    # exact cells
    ll = nb_loglik(ex[3], exp.(log_d[ex[1]] .+ curve[ex[2]]), rk[ex[2]])
    # heaped cells: log Σ_{v ∈ interval} pmf(v)
    for (h, w) in ((h5, 5), (h10, 10))
        isempty(h[1]) && continue
        ll += nb_interval_loglik(h[3], w, exp.(log_d[h[1]] .+ curve[h[2]]), rk[h[2]])
    end
    Turing.@addlogprob! ll
    return logp_h
end

"""
    fit_concave_heap(data, prior; n_warmup, n_samples, n_chains, target_accept, rng) -> (draws, chain, seconds)
"""
function fit_concave_heap(data::ARDData, prior::NSUMPrior, model = nothing; n_warmup::Int = 1000, n_samples::Int = 1000,
                          n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng())
    ex, h5, h10 = heaping_intervals(data.Y)
    pp, ps = _p_priors(prior)
    tm = concave_heap_nsum(ex, h5, h10, data.design.p_known, data.design.n, prior.μ_d, prior.σ_d, pp, ps)
    chain, t = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = true)
    theta_draws(chain, prior), chain, t
end
