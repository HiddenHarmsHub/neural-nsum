# Shared pieces of the Turing baselines: imports, NUTS runner, θ extraction, diagnostics.
# Every baseline model samples μ_d ~ prior.μ_d, σ_d ~ prior.σ_d and x ~ the hidden-prevalence
# priors on their own scales, so θ is extracted the same way for all of them.

using Turing, MCMCChains, Random, DataFrames, Statistics, LinearAlgebra
using Turing: DynamicPPL
using ReverseDiff
import ChainRulesCore
using NeuralNSUM: NSUMPrior, PrevalencePrior, ARDData, ARDDesign, known_block, hidden_block,
                  K_known, K_hidden, cluster_index

"Natural-log prevalences from the sampled x, given each prior's scale."
_logp(x, scales) = [s === :p ? log(x[k]) : s === :log10p ? x[k] * log(10) : x[k] for (k, s) in enumerate(scales)]

_p_priors(prior::NSUMPrior) = ([pp.dist for pp in prior.p], [pp.scale for pp in prior.p])

"""
    run_nuts(model; n_warmup, n_samples, n_chains, target_accept, rng, compile = true,
             initial_params = nothing) -> (chain, seconds)

NUTS with reverse-mode AD (ReverseDiff). `compile = true` records the tape once, which is
valid only when the log density has no value-dependent branches. BLAS runs single-threaded
during sampling.
"""
function run_nuts(model; n_warmup::Int, n_samples::Int, n_chains::Int, target_accept::Float64,
                  rng, compile::Bool = true, initial_params = nothing)
    sampler = NUTS(n_warmup, target_accept; adtype = AutoReverseDiff(; compile))
    nb = BLAS.get_num_threads()
    local chain
    BLAS.set_num_threads(1)              # chains run on Julia threads; small BLAS calls only lose from threading
    t = try
        kw = initial_params === nothing ? (;) : (; initial_params)
        @elapsed chain = sample(rng, model, sampler, MCMCThreads(), n_samples, n_chains;
                                progress = false, chain_type = MCMCChains.Chains, kw...)
    finally
        BLAS.set_num_threads(nb)
    end
    chain, t
end

"""
    theta_draws(chain, prior) -> d × N matrix of θ = [μ_d, σ_d, log p_1, …]
"""
function theta_draws(chain, prior::NSUMPrior)
    Kh = length(prior.p)
    μ = vec(Array(chain[:μ_d])); σ = vec(Array(chain[:σ_d]))
    logp = map(1:Kh) do k
        x = vec(Array(chain[Symbol("x[$k]")]))
        s = prior.p[k].scale
        s === :p ? log.(x) : s === :log10p ? x .* log(10) : x
    end
    permutedims(hcat(μ, σ, logp...))
end

"""
    hmc_diagnostics_ok(chain, Kh; rhat = 1.01, ess = 400) -> (ok, rhat_max, ess_min)

R̂ and bulk ESS, checked on θ only (μ_d, σ_d and the hidden prevalences). Nuisance parameters
such as SBM block labels may switch between chains without affecting θ.
"""
function hmc_diagnostics_ok(chain, Kh::Int; rhat::Float64 = 1.01, ess::Float64 = 400.0)
    syms = vcat([:μ_d, :σ_d], [Symbol("x[$k]") for k in 1:Kh])
    df = DataFrame(summarystats(chain[:, syms, :]))
    rmax = maximum(df.rhat); emin = minimum(df.ess_bulk)
    (rmax < rhat && emin > ess, rmax, emin)
end
