# Published NSUM models, as competitors for every simulator. Like the other baselines they
# give draws of θ = [μ_d, σ_d, log p_k], with log d_i ~ N(μ_d, σ_d) and the hidden-prevalence
# prior of the experiment; the known prevalences are fixed (the scaling step of both papers).
# Degrees are centred: each d_i is well identified by its 26 counts (see tractable.jl).
#
# zheng_od   Zheng, Salganik & Gelman (2006, JASA), overdispersed NSUM:
#              y_ik ~ NegBin(mean d_i p_k, variance ω_k d_i p_k),  1/ω_k ~ U(0, 1)
#            (their prior). The overdispersion is group-specific and multiplicative, so the
#            NegBin size is d_i p_k / (ω_k − 1).
# laga_corr  Laga, Bao & Niu (2023, JASA), correlated NSUM:
#              y_ik ~ Poisson(exp(log d_i + log p_k + b_ik)),
#              b_i ~ N_K(−τ²/2, diag(τ) Ω diag(τ)),  Ω ~ LKJ(2),  τ_k ~ half-N(0, 2).
#            The −τ_k²/2 keeps E[exp(b_ik)] = 1, so p_k stays the prevalence. The half-N(0, 2)
#            prior allows the overdispersion seen in ESPHS (ω ≈ 13 at mean counts ≈ 0.3 needs
#            τ ≈ 1.9). Non-centred: b_i = −τ²/2 + diag(τ) L z_i, with L the Cholesky factor
#            of Ω. It has n × K latents, so it is the most expensive baseline.

# Both likelihoods are single primitives (RDPrimitive, common.jl) taking the low-dimensional
# inputs (log d, log p, …). Built from broadcasts, the n × K terms were traced scalar by scalar
# (log p comes out of vcat as an array of TrackedReals): 69 ms and 25 ms per gradient at n = 500.

# ---- Zheng et al. (2006) ----------------------------------------------------------------

"""
    zheng_loglik(log_d, logp, invω, Y) = Σ_ik NegBin log-pmf(y_ik; mean μ_ik, size μ_ik c_k),
    μ_ik = d_i p_k, c_k = 1/(ω_k − 1) = invω_k/(1 − invω_k).
"""
function zheng_loglik(log_d, logp, invω, Y)
    μ = exp.(log_d .+ logp')
    nb_loglik(Y, μ, μ .* (invω ./ (1 .- invω))')
end
struct ZhengLik <: RDPrimitive end
prim_forward(::ZhengLik, (log_d, logp, invω), (Y,)) = zheng_loglik(log_d, logp, invω, Y)
function prim_grads(::ZhengLik, (log_d, logp, invω), (Y,))
    c = invω ./ (1 .- invω)
    μ = exp.(log_d .+ logp'); r = μ .* c'
    gr = _nb_dr.(Y, μ, r)
    G = (_nb_dμ.(Y, μ, r) .+ gr .* c') .* μ                    # ∂/∂log μ_ik
    (vec(sum(G; dims = 2)), vec(sum(G; dims = 1)), vec(sum(gr .* μ; dims = 1)) ./ (1 .- invω) .^ 2)
end
zheng_loglik(log_d::_RDArr, logp::_RDArr, invω::_RDArr, Y) = rd_call(ZhengLik(), (log_d, logp, invω), (Y,))

@model function zheng_od_nsum(Y, p_known, n, μ_prior, σ_prior, p_priors, p_scales)
    K = size(Y, 2)
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    log_d ~ filldist(Normal(μ_d, σ_d), n)
    invω ~ filldist(Uniform(0.0, 1.0), K)
    logp = vcat(log.(p_known), logp_h)
    Turing.@addlogprob! zheng_loglik(log_d, logp, invω, Y)
    return logp_h
end

"""
    fit_zheng_od(data, prior, model = nothing; n_warmup, n_samples, n_chains, target_accept, rng)
        -> (draws, chain, seconds)
"""
function fit_zheng_od(data::ARDData, prior::NSUMPrior, model = nothing; n_warmup::Int = 1000, n_samples::Int = 1000,
                      n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng())
    Y = Float64.(data.Y)
    pp, ps = _p_priors(prior)
    tm = zheng_od_nsum(Y, data.design.p_known, size(Y, 1), prior.μ_d, prior.σ_d, pp, ps)
    chain, t = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = true)
    theta_draws(chain, prior), chain, t
end

# ---- Laga et al. (2023) -----------------------------------------------------------------

"""
    laga_loglik(log_d, a, M, Z, Yt) = Σ_ki [y_ki η_ki − exp(η_ki)],  η = a .+ log_d' .+ M Z
(Poisson, dropping log y!), with a = log p − τ²/2 (K), M = diag(τ) L (K × K), Z (K × n).
"""
function laga_loglik(log_d, a, M, Z, Yt)
    η = a .+ log_d' .+ M * Z
    sum(Yt .* η .- exp.(η))
end
struct LagaLik <: RDPrimitive end
prim_forward(::LagaLik, (log_d, a, M, Z), (Yt,)) = laga_loglik(log_d, a, M, Z, Yt)
function prim_grads(::LagaLik, (log_d, a, M, Z), (Yt,))
    G = Yt .- exp.(a .+ log_d' .+ M * Z)                         # K × n
    (vec(sum(G; dims = 1)), vec(sum(G; dims = 2)), G * Z', M' * G)
end
laga_loglik(log_d::_RDArr, a::_RDArr, M::_RDArr, Z::_RDArr, Yt) = rd_call(LagaLik(), (log_d, a, M, Z), (Yt,))

@model function laga_corr_nsum(Yt, p_known, n, μ_prior, σ_prior, p_priors, p_scales)
    K = size(Yt, 1)                                            # Yt is K × n
    μ_d ~ μ_prior
    σ_d ~ σ_prior
    x ~ arraydist(p_priors)
    logp_h = _logp(x, p_scales)
    log_d ~ filldist(Normal(μ_d, σ_d), n)
    τ ~ filldist(truncated(Normal(0.0, 2.0); lower = 0.0), K)
    Ω ~ LKJCholesky(K, 2.0)
    Z ~ filldist(Normal(), K, n)
    logp = vcat(log.(p_known), logp_h)
    Turing.@addlogprob! laga_loglik(log_d, logp .- τ .^ 2 ./ 2, τ .* Ω.L, Z, Yt)
    return logp_h
end

"""
    fit_laga_corr(data, prior, model = nothing; n_warmup, n_samples, n_chains, target_accept, rng)
        -> (draws, chain, seconds)
"""
function fit_laga_corr(data::ARDData, prior::NSUMPrior, model = nothing; n_warmup::Int = 1000, n_samples::Int = 1000,
                       n_chains::Int = 4, target_accept::Float64 = 0.8, rng = Random.default_rng())
    Yt = permutedims(Float64.(data.Y))
    pp, ps = _p_priors(prior)
    tm = laga_corr_nsum(Yt, data.design.p_known, size(Yt, 2), prior.μ_d, prior.σ_d, pp, ps)
    chain, t = run_nuts(tm; n_warmup, n_samples, n_chains, target_accept, rng, compile = true)
    theta_draws(chain, prior), chain, t
end
