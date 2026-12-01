# Smoke test of the HMC baselines on small data sets.
#   julia --project=. -t 4 scripts/smoke_hmc.jl
#
# 1. Gradient check: every baseline's compiled ReverseDiff gradient against ForwardDiff, at two
#    points (the second catches a compiled tape replaying stale values, which is what
#    ReverseDiff's own @grad_from_chainrules does with the SBM mixture primitive).
#    Plus the exact SeqRecall sampler: its visibility/parameter mapping against the simulator, and
#    the compiled complete-data gradient after the latent regimes and counts are redrawn in place.
# 2. A short fit of each baseline (standard Poisson, Poisson SBM, cluster RE, concave + heaping,
#    Zheng et al. 2006, Laga et al. 2023).
using NeuralNSUM, Random, DataFrames, Statistics
include(joinpath(@__DIR__, "..", "baselines", "baselines.jl"))
using Turing: DynamicPPL
const LDP = Turing.LogDensityProblems

prior = esphs_sim_prior()
design = esphs_subdesign(150; rng = Xoshiro(20261204))
pp, ps = _p_priors(prior)
cases = [("standard_poisson", StandardNSUM(count = :poisson)), ("sbm_poisson", SBMNSUM(count = :poisson)),
         ("cluster_re", ClusteredNSUM()), ("concave_heap", SeqRecallNSUM()),
         ("zheng_od", ClusteredNSUM()), ("laga_corr", ClusteredNSUM())]

println("Gradient check (compiled ReverseDiff vs ForwardDiff):")
for (method, m) in cases
    θ = sample_theta(prior, Xoshiro(3))
    data = simulate_data(m, θ, design; rng = Xoshiro(4))
    Y = Float64.(data.Y); r = vec(sum(Y; dims = 2)); n = size(Y, 1)
    tm = if method == "standard_poisson"
        nothing        # checked through its fit below
    elseif method == "sbm_poisson"
        sbm_poisson_nsum(Y, r, design.p_known, n, m.B, prior.μ_d, prior.σ_d, pp, ps,
                         m.π_conc, m.ω_conc, m.ω_known_conc, m.known_structure, m.λ_dist)
    elseif method == "cluster_re"
        cid, sizes = cluster_index(design); M = zeros(length(sizes), n)
        for i in 1:n; M[cid[i], i] = 1.0; end
        cluster_re_nsum(r, M * Y, M, design.p_known, n, length(sizes), prior.μ_d, prior.σ_d, pp, ps)
    elseif method == "zheng_od"
        zheng_od_nsum(Y, design.p_known, n, prior.μ_d, prior.σ_d, pp, ps)
    elseif method == "laga_corr"
        laga_corr_nsum(permutedims(Y), design.p_known, n, prior.μ_d, prior.σ_d, pp, ps)
    else
        ex, h5, h10 = heaping_intervals(data.Y)
        concave_heap_nsum(ex, h5, h10, design.p_known, n, prior.μ_d, prior.σ_d, pp, ps)
    end
    tm === nothing && continue
    vi = DynamicPPL.link(DynamicPPL.VarInfo(tm), tm)
    f = DynamicPPL.LogDensityFunction(tm, DynamicPPL.getlogjoint_internal, vi; adtype = AutoReverseDiff(; compile = true))
    g = DynamicPPL.LogDensityFunction(tm, DynamicPPL.getlogjoint_internal, vi; adtype = AutoForwardDiff())
    errs = map((1, 2)) do s
        x = randn(Xoshiro(s), LDP.dimension(f)) .* 0.3
        _, g1 = LDP.logdensity_and_gradient(f, x); _, g2 = LDP.logdensity_and_gradient(g, x)
        maximum(abs.(g1 .- g2)) / max(1.0, maximum(abs.(g2)))
    end
    println("  $method: relative error ", round.(errs; sigdigits = 2), all(errs .< 1e-8) ? "  ok" : "  FAIL")
end

import ForwardDiff
let m = SeqRecallNSUM(), d20 = esphs_subdesign(20; rng = Xoshiro(20261204))
    sp = SRSpec(d20, prior, m)
    θ = sample_theta(prior, Xoshiro(1)); η = sample_nuisance(m, d20, Xoshiro(2))
    Y, lat = simulate_full(m, θ, η, d20, Xoshiro(3))
    gtrue = vcat(θ[1], θ[2], θ[3:end] ./ log(10), [getfield(η, s) for s in SR_NUISANCE])
    u = zeros(sr_dim(sp)); for j in eachindex(gtrue); u[j] = _untr(sp.gdists[j], gtrue[j]); end
    u[sp.off.v] .= vec(η.v); u[sp.off.ev] .= η.e
    q = sr_params(sp, u)
    p = vcat(d20.p_known, exp.(θ[3:end]))
    e1 = maximum(abs.(q[3] .- log.(p) .- log.(lat.τ)))
    println("  seqrecall_exact: visibility vs simulator max error ", round(e1; sigdigits = 2), e1 < 1e-10 ? "  ok" : "  FAIL")
    st = SRState(Y, sp); sr_ffbs_sweep!(Xoshiro(4), st, sp, u)
    consts = sr_consts(st, sp)
    L(w) = (r = sr_params(sp, w); r[1] + sr_complete_loglik(r[2], r[3], r[4], r[5], r[6], r[7], r[8], consts...))
    tape = ReverseDiff.compile(ReverseDiff.GradientTape(L, u))
    sr_ffbs_sweep!(Xoshiro(5), st, sp, u .+ 0.05 .* randn(Xoshiro(6), length(u)))       # new latents, in place
    w = u .+ 0.1 .* randn(Xoshiro(7), length(u))
    g1 = ReverseDiff.gradient!(similar(w), tape, w); g2 = ForwardDiff.gradient(L, w)
    e2 = maximum(abs.(g1 .- g2)) / maximum(abs.(g2))
    println("  seqrecall_exact: compiled gradient after redrawing latents, relative error ", round(e2; sigdigits = 2), e2 < 1e-8 ? "  ok" : "  FAIL")
end

println("\nShort fits (2 chains × (200 + 200)):")
for (method, m) in vcat(cases, [("seqrecall_exact", SeqRecallNSUM())])
    θ = sample_theta(prior, Xoshiro(3))
    data = simulate_data(m, θ, design; rng = Xoshiro(4))
    kw = method == "seqrecall_exact" ? (; n_explore = 2, explore_warmup = 50, explore_samples = 20) : (;)
    draws, chain, secs = fit_baseline(method, data, prior, m; n_warmup = 200, n_samples = 200, n_chains = 2, rng = Xoshiro(5), kw...)
    ok, rmax, emin = hmc_diagnostics_ok(chain, K_hidden(design); ess = 50.0)
    Q = draws_to_quantiles([draws], [0.025, 0.5, 0.975])
    println("  $method: $(round(secs; digits = 1)) s, R̂max $(round(rmax; digits = 3)), ESSmin $(round(emin)), ",
            "θ in 95%: ", Int.(Q[:, 1, 1] .<= θ .<= Q[:, 3, 1]))
end
