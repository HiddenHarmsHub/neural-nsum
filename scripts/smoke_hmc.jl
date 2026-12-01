# Smoke test of the HMC baselines on small data sets.
#   julia --project=. -t 4 scripts/smoke_hmc.jl
#
# 1. Gradient check: every baseline's compiled ReverseDiff gradient against ForwardDiff, at two
#    points (the second catches a compiled tape replaying stale values, which is what
#    ReverseDiff's own @grad_from_chainrules does with the SBM mixture primitive).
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

println("\nShort fits (2 chains × (200 + 200)):")
for (method, m) in cases
    θ = sample_theta(prior, Xoshiro(3))
    data = simulate_data(m, θ, design; rng = Xoshiro(4))
    draws, chain, secs = fit_baseline(method, data, prior, m; n_warmup = 200, n_samples = 200, n_chains = 2, rng = Xoshiro(5))
    ok, rmax, emin = hmc_diagnostics_ok(chain, K_hidden(design); ess = 50.0)
    Q = draws_to_quantiles([draws], [0.025, 0.5, 0.975])
    println("  $method: $(round(secs; digits = 1)) s, R̂max $(round(rmax; digits = 3)), ESSmin $(round(emin)), ",
            "θ in 95%: ", Int.(Q[:, 1, 1] .<= θ .<= Q[:, 3, 1]))
end
