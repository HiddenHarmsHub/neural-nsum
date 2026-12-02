# Shared pieces of the Turing baselines: imports, NUTS runner, θ extraction, diagnostics.
# Every baseline model samples μ_d ~ prior.μ_d, σ_d ~ prior.σ_d and x ~ the hidden-prevalence
# priors on their own scales, so θ is extracted the same way for all of them.

using Turing, MCMCChains, Random, DataFrames, Statistics, LinearAlgebra
using Turing: DynamicPPL
using ReverseDiff
import ChainRulesCore
import AdvancedHMC
using NeuralNSUM: NSUMPrior, PrevalencePrior, ARDData, ARDDesign, known_block, hidden_block,
                  K_known, K_hidden, cluster_index, answer_order, reference_prevalence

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
such as SBM block labels may switch between chains without affecting θ. With
`hidden_only = true`, only the hidden prevalences are checked: under SeqRecallNSUM the degree
level μ_d sits on a ridge with recall, κ and the estimation bias that the data do not resolve
(the exact sampler mixes it at ESS ≈ 10), while the prevalences are nearly uncorrelated with
it (|r| ≤ 0.12) and mix well; see scripts/12_hmc.jl.
"""
function hmc_diagnostics_ok(chain, Kh::Int; rhat::Float64 = 1.01, ess::Float64 = 400.0, hidden_only::Bool = false)
    syms = vcat(hidden_only ? Symbol[] : [:μ_d, :σ_d], [Symbol("x[$k]") for k in 1:Kh])
    df = DataFrame(summarystats(chain[:, syms, :]))
    rmax = maximum(df.rhat); emin = minimum(df.ess_bulk)
    (rmax < rhat && emin > ess, rmax, emin)
end

# ---- custom ReverseDiff primitives ------------------------------------------------------------
#
# A primitive is a subtype of `RDPrimitive` with two methods:
#   prim_forward(f, vals, consts) -> value                  (vals: plain arrays for the tracked inputs)
#   prim_grads(f, vals, consts)   -> tuple of ∂value/∂vals  (same shapes as vals)
# `rd_call(f, tracked, consts)` records it as one tape instruction. Unlike ReverseDiff.@grad and
# @grad_from_chainrules, the forward pass recomputes from the current input values every time,
# so the primitive is correct on compiled tapes (theirs replay the recording-time pullback).
# Inputs may be TrackedArrays or arrays of TrackedReals (e.g. from hcat or indexing).
# The constants are held through a Ref: ReverseDiff's `capture` copies every untracked array
# input of an instruction, which would freeze arrays that the caller updates in place between
# gradient calls (the SeqRecall Gibbs sampler does). A Ref is not copied.

abstract type RDPrimitive end

const _RDArr = Union{ReverseDiff.TrackedArray, AbstractArray{<:ReverseDiff.TrackedReal}}
_rdval(x::ReverseDiff.TrackedArray) = ReverseDiff.value(x)
_rdval(x::AbstractArray{<:ReverseDiff.TrackedReal}) = ReverseDiff.value.(x)
_rdval(x::AbstractArray) = x
_rdinc!(x::_RDArr, g) = ReverseDiff.increment_deriv!(x, g)
_rdinc!(x, g) = nothing
_rdpull!(x::_RDArr) = ReverseDiff.pull_value!(x)
_rdpull!(x) = nothing

function rd_call(f::RDPrimitive, tracked::Tuple, consts::Tuple)
    tp = ReverseDiff.tape(tracked...)
    v = prim_forward(f, map(_rdval, tracked), consts)
    out = ReverseDiff.track(v, tp)
    ReverseDiff.record!(tp, ReverseDiff.SpecialInstruction, f, (tracked..., Ref(consts)), out, Ref{Any}(length(tracked)))
    out
end

function ReverseDiff.special_forward_exec!(ins::ReverseDiff.SpecialInstruction{<:RDPrimitive})
    nt = ins.cache[]
    tracked = ins.input[1:nt]; consts = ins.input[nt + 1][]
    foreach(_rdpull!, tracked)
    ReverseDiff.value!(ins.output, prim_forward(ins.func, map(_rdval, tracked), consts))
    nothing
end

function ReverseDiff.special_reverse_exec!(ins::ReverseDiff.SpecialInstruction{<:RDPrimitive})
    nt = ins.cache[]
    tracked = ins.input[1:nt]; consts = ins.input[nt + 1][]
    Δ = ReverseDiff.deriv(ins.output)
    gs = prim_grads(ins.func, map(_rdval, tracked), consts)
    foreach((t, g) -> _rdinc!(t, Δ .* g), tracked, gs)
    ReverseDiff.unseed!(ins.output)
    nothing
end
