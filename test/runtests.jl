using NeuralNSUM, Test, Random, Statistics, Distributions, LinearAlgebra, Flux
using NeuralNSUM: split_theta, block_prevalences, _fwd, _inv, summary_dim
using NeuralEstimators: quantileloss

const RUN_TRAIN = get(ENV, "NEURALNSUM_TEST_TRAIN", "1") == "1"

# The exact SeqRecall likelihood (baselines/seqrecall_exact.jl; no Turing needed).
module SRExact
    using Random
    using Distributions: SpecialFunctions
    using .SpecialFunctions: loggamma
    include(joinpath(@__DIR__, "..", "baselines", "seqrecall_exact.jl"))
end

"Pooled ratio Σ y_k / Σ d over `R` replicate data sets: a direct estimate of the marginal prevalence."
function marginal_ratio(model, θ, design; R = 200, rng = Xoshiro(1))
    num = zeros(K_total(design)); den = 0.0
    for _ in 1:R
        η = sample_nuisance(model, design, rng)
        Y, lat = simulate_full(model, θ, η, design, rng)
        num .+= vec(sum(Y; dims = 1)); den += sum(lat.d)
    end
    num ./ den
end

@testset "NeuralNSUM" begin

@testset "design and priors" begin
    d = toy_design()
    @test (K_known(d), K_hidden(d), K_total(d)) == (3, 3, 6)
    prior = default_sim_prior()
    θ = sample_theta(prior, Xoshiro(1))
    @test length(θ) == 5 && all(θ[3:end] .< 0)
    lo, hi = parameter_bounds(prior)
    @test lo[1:2] == [5.0, 0.3] && hi[1:2] == [6.5, 1.0]
    @test all(isinf, lo[3:5]) && all(hi[3:5] .== 0)
    # log10-scale prior
    pr10 = NSUMPrior(Uniform(3, 5), Uniform(0.5, 2.5), [PrevalencePrior(Uniform(-5, -1.5), :log10p)])
    l10, h10 = parameter_bounds(pr10)
    @test l10[3] ≈ -5log(10) && h10[3] ≈ -1.5log(10)
    @test all(l10[3] .<= sample_thetas(pr10, 1000, Xoshiro(2))[3, :] .<= h10[3])
end

@testset "bounded transform is increasing and invertible" begin
    T = BoundedTransform(default_sim_prior())
    Θ = Float64.(sample_thetas(default_sim_prior(), 500, Xoshiro(3)))
    U = to_unbounded(T, Θ)
    @test maximum(abs.(from_unbounded(T, U) .- Θ)) < 1e-6
    for (l, h) in [(0.0, 1.0), (-Inf, 0.0), (0.3, Inf), (-Inf, Inf)]
        xs = sort(clamp.(randn(Xoshiro(4), 50) .* 0.2 .+ (isfinite(l) && isfinite(h) ? 0.5 : (isfinite(h) ? -1 : 1)),
                         l + 1e-3, h - 1e-3))
        us = _fwd.(xs, l, h)
        @test issorted(us)
        @test _inv.(us, l, h) ≈ xs atol = 1e-6
    end
    # extreme unbounded values map back inside the support
    @test all(5.0 .<= from_unbounded(T, [-50.0 50.0; -50 50; 0 0; 0 0; 0 0])[1, :] .<= 6.5)
end

@testset "reproducibility" begin
    d = toy_design(n = 100)
    θ = sample_theta(default_sim_prior(), Xoshiro(5))
    for m in (StandardNSUM(), StandardNSUM(count = :poisson), SBMNSUM(), LatentSpaceNSUM(), RecallSubsetNSUM())
        @test simulate(m, θ, d; rng = Xoshiro(9)) == simulate(m, θ, d; rng = Xoshiro(9))
        @test size(simulate(m, θ, d; rng = Xoshiro(9))) == (100, 6)
    end
    # the threaded training simulator is seed-deterministic
    prior = default_sim_prior()
    U = make_sampler(prior; rng = Xoshiro(1))(8)
    s1 = make_simulator(SBMNSUM(), d, prior; rng = Xoshiro(2))(U)
    s2 = make_simulator(SBMNSUM(), d, prior; rng = Xoshiro(2))(U)
    @test s1.X == s2.X && s1.S == s2.S
end

@testset "marginal prevalence is preserved (estimand fix)" begin
    d = toy_design(n = 400)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    p = vcat(d.p_known, exp.(θ[3:end]))
    for m in (StandardNSUM(), StandardNSUM(count = :poisson),
              SBMNSUM(λ_dist = Uniform(0.85, 0.9)),
              SBMNSUM(λ_dist = Uniform(0.85, 0.9), known_structure = false),
              LatentSpaceNSUM(), LatentSpaceNSUM(known_structure = true),
              SBMNSUM(λ_dist = Uniform(0.85, 0.9), count = :poisson))
        r = marginal_ratio(m, θ, d; R = 300)
        @test all(abs.(r ./ p .- 1) .< 0.06)
    end
    # Recall-subset preserves p only for the effective degree d·q
    rng = Xoshiro(7); num = zeros(6); den = 0.0
    for _ in 1:300
        m = RecallSubsetNSUM(); η = sample_nuisance(m, d, rng)
        Y, lat = simulate_full(m, θ, η, d, rng)
        num .+= vec(sum(Y; dims = 1)); den += sum(lat.d .* lat.q)
    end
    @test all(abs.(num ./ den ./ p .- 1) .< 0.06)
end

@testset "block_prevalences water-filling keeps the marginal" begin
    π = [0.05, 0.25, 0.7]; ω = [0.9 0.1; 0.05 0.5; 0.05 0.4]
    p = [0.2, 0.01]                         # 0.2·0.9/0.05 = 3.6 > 1 → capped
    φ = block_prevalences(p, π, ω)
    @test all(0 .<= φ .<= 1)
    @test vec(sum(π .* φ; dims = 1)) ≈ p rtol = 1e-6
end

@testset "nesting" begin
    d = toy_design(n = 2000)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    # SBM with λ = 0 matches standard Binomial NSUM in distribution (compare the moments)
    Ys = simulate(SBMNSUM(λ_dist = Uniform(0, 1e-9)), θ, d; rng = Xoshiro(1))
    Ystd = simulate(StandardNSUM(), θ, d; rng = Xoshiro(2))
    @test mean(Ys; dims = 1) ≈ mean(Ystd; dims = 1) rtol = 0.1
    # Recall-subset with q ≈ 1 matches standard Poisson NSUM
    Yr = simulate(RecallSubsetNSUM(mq_dist = Uniform(0.999, 0.9999), κq_dist = Uniform(1e5, 1e6)), θ, d; rng = Xoshiro(3))
    Yp = simulate(StandardNSUM(count = :poisson), θ, d; rng = Xoshiro(4))
    @test mean(Yr; dims = 1) ≈ mean(Yp; dims = 1) rtol = 0.1
end

@testset "signatures behave under the null" begin
    # Standard NSUM data have no cluster ICC, a concavity slope of ≈ 1 and no heaping
    d = toy_design(n = 2000, p_known = collect(range(0.002, 0.03; length = 10)), K_hidden = 2,
                   cluster_size = 20)
    θ = [5.0, 0.5, log(0.01), log(0.002)]
    data = simulate_data(StandardNSUM(count = :poisson), θ, d; rng = Xoshiro(11))
    icc = cluster_icc(data; nperm = 99, rng = Xoshiro(1))
    @test abs(icc.icc[icc.item .== "pooled_mean"][1]) < 0.02
    @test icc.p_global[icc.item .== "pooled_mean"][1] > 0.01
    c = concavity(data; nboot = 99, rng = Xoshiro(2))
    @test abs(c.slope - 1) < 0.05
    hp = heaping_profile(data)
    @test 0.5 < hp.heap_index < 1.5
    # SBM data with known-population block structure give a larger top eigenvalue than standard data
    ds = simulate_data(SBMNSUM(λ_dist = Uniform(0.8, 0.9), ω_known_conc = 0.3), θ, d; rng = Xoshiro(12))
    @test residual_eigen(residual_correlation(ds))[1] > residual_eigen(residual_correlation(data))[1]
    # ICC estimator check: a strong cluster effect is detected
    g = repeat(1:50, inner = 20); x = randn(Xoshiro(3), 1000) .+ repeat(randn(Xoshiro(4), 50), inner = 20)
    @test oneway_icc(x, g) > 0.3
end

# ---- P2: clustered-community and sequential recall ------------------------

"Column means and variances, for comparing two simulators in distribution."
colmoments(Y) = (vec(mean(Y; dims = 1)), vec(var(Y; dims = 1)))
"Column means and variances averaged over replicate data sets (variances of lognormal-degree counts are noisy)."
function repmoments(m, θ, d; seed, R = 8)
    ms = [colmoments(simulate(m, θ, d; rng = Xoshiro(seed + r))) for r in 1:R]
    (mean(first.(ms)), mean(last.(ms)))
end

"SeqRecallNSUM with every response component at its nesting value: always enumerate, no fatigue, no interviewer effect."
seq_enumerate_only(; kw...) = SeqRecallNSUM(; α0_dist = Dirac(Inf), sα_dist = Dirac(0.0), κ_dist = Dirac(0.0),
                                             γ_dist = Dirac(0.0), sI_dist = Dirac(0.0), ψ_dist = Dirac(0.0),
                                             sτ_dist = Dirac(0.0), kw...)

@testset "clustered and sequential recall: design helpers" begin
    d = toy_design(n = 10)
    o, g = answer_order(d)
    @test o == 1:6 && all(g .== 0)
    d2 = with_design(d; position = [1, 2, 3, 200, 201, 202], instrument = vcat(1:3, 100:130, 200:202))
    o2, g2 = answer_order(d2)
    @test g2 == [0, 0, 0, 31, 0, 0]
    @test_throws ErrorException with_design(d; instrument = [1, 2, 3])   # positions missing from instrument
    dc = toy_design(n = 50, cluster_size = 10)
    cid, sizes = cluster_index(dc)
    @test sizes == fill(10, 5) && cid[11] == 2
    @test NeuralNSUM.heap(Xoshiro(1), 23.0; h5 = 0, h10 = 1) == 20
    @test NeuralNSUM.heap(Xoshiro(1), 7.6; h5 = 1, h10 = 0) == 10
    @test NeuralNSUM.heap(Xoshiro(1), 3.4; h5 = 1, h10 = 1) == 3
    @test NeuralNSUM.heap(Xoshiro(1), 12.0; h5 = 0, h10 = 0) == 12
end

@testset "clustered and sequential recall: marginal prevalence" begin
    d = toy_design(n = 400, cluster_size = 20)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    p = vcat(d.p_known, exp.(θ[3:end]))
    strong = (a_dist = Uniform(0.85, 0.9), local_dist = Uniform(0.3, 0.4), Sbar_dist = Uniform(40, 60),
              ρd_dist = Uniform(0.2, 0.25))
    for m in (ClusteredNSUM(; strong...), ClusteredNSUM(; community = :latent, strong...),
              ClusteredNSUM(; block_by = :respondent, strong...),
              ClusteredNSUM(; community = :none, strong...))
        r = marginal_ratio(m, θ, d; R = 300)
        @test all(abs.(r ./ p .- 1) .< 0.08)
    end
    # sequential recall distorts the reports on purpose, but with visibility off the latent counts x keep p
    rng = Xoshiro(5); m = SeqRecallNSUM(ψ_dist = Dirac(0.0), sτ_dist = Dirac(0.0)); num = zeros(6); den = 0.0
    for _ in 1:200
        Y, lat = simulate_full(m, θ, sample_nuisance(m, d, rng), d, rng)
        num .+= vec(sum(lat.x; dims = 1)); den += sum(lat.d)
    end
    @test all(abs.(num ./ den ./ p .- 1) .< 0.06)
    # the cluster-level degree effect leaves log d ~ N(μ_d, σ_d²) marginally
    dl = Float64[]
    for s in 1:100
        _, lat = simulate_full(ClusteredNSUM(; strong...), θ, sample_nuisance(ClusteredNSUM(; strong...), d, Xoshiro(s)), d, Xoshiro(s))
        append!(dl, log.(lat.d))
    end
    @test mean(dl) ≈ θ[1] atol = 0.03
    @test std(dl) ≈ θ[2] atol = 0.03
end

@testset "clustered and sequential recall: nesting" begin
    d = toy_design(n = 3000, cluster_size = 20)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    off = (local_dist = Dirac(0.0), ρd_dist = Dirac(0.0))
    avg(f; R = 8) = (ms = [colmoments(f(r)) for r in 1:R]; (mean(first.(ms)), mean(last.(ms))))
    # λ_loc = ρ_d = 0 with per-respondent blocks is SBMNSUM, given the same nuisance (π, ω, assortativity)
    msbm = SBMNSUM(λ_dist = Dirac(0.8), ω_known_conc = 1.0)
    ηs = sample_nuisance(msbm, d, Xoshiro(1))
    mcl = ClusteredNSUM(; block_by = :respondent, off...)
    ηc = merge(sample_nuisance(mcl, d, Xoshiro(2)), (a = ηs.λ, π = ηs.π, ω = ηs.ω))
    mc, vc = avg(r -> first(simulate_full(mcl, θ, merge(ηc, (unit = rand(Xoshiro(100 + r), Categorical(ηs.π), d.n),)), d, Xoshiro(r))))
    ms, vs = avg(r -> first(simulate_full(msbm, θ, ηs, d, Xoshiro(50 + r))))
    @test mc ≈ ms rtol = 0.1
    @test vc ≈ vs rtol = 0.15
    # the Poisson SBM with λ = 0 is standard Poisson NSUM
    mc, vc = repmoments(SBMNSUM(λ_dist = Dirac(0.0), count = :poisson), θ, d; seed = 900)
    ms, vs = repmoments(StandardNSUM(count = :poisson), θ, d; seed = 1000)
    @test mc ≈ ms rtol = 0.1
    @test vc ≈ vs rtol = 0.15
    @test model_name(SBMNSUM(count = :poisson)) == "sbm_poisson" && model_name(SBMNSUM()) == "sbm"
    # … and with no community structure it is standard Binomial NSUM
    mc, vc = repmoments(ClusteredNSUM(; community = :none, off...), θ, d; seed = 300)
    ms, vs = repmoments(StandardNSUM(), θ, d; seed = 400)
    @test mc ≈ ms rtol = 0.1
    @test vc ≈ vs rtol = 0.15
    # always-enumerate sequential recall is recall-subset …
    q = (mq_dist = Dirac(0.6), κq_dist = Dirac(10.0))
    mc, vc = repmoments(seq_enumerate_only(; q...), θ, d; seed = 500)
    ms, vs = repmoments(RecallSubsetNSUM(; q...), θ, d; seed = 600)
    @test mc ≈ ms rtol = 0.1
    @test vc ≈ vs rtol = 0.15
    # … and with q ≡ 1 it is standard Poisson NSUM
    mc, vc = repmoments(seq_enumerate_only(; mq_dist = Dirac(1.0), κq_dist = Dirac(Inf)), θ, d; seed = 700)
    ms, vs = repmoments(StandardNSUM(count = :poisson), θ, d; seed = 800)
    @test mc ≈ ms rtol = 0.1
    @test vc ≈ vs rtol = 0.15
end

@testset "clustered and sequential recall: signatures" begin
    d = toy_design(n = 2000, p_known = collect(range(0.002, 0.03; length = 10)), K_hidden = 2,
                   cluster_size = 20)
    θ = [5.0, 0.5, log(0.01), log(0.002)]
    pooled(data) = (t = cluster_icc(data; nperm = 49, rng = Xoshiro(1)); t.icc[t.item .== "pooled_mean"][1])
    logdeg(data) = (t = cluster_icc(data; nperm = 49, rng = Xoshiro(1)); t.icc[t.item .== "log_degree"][1])
    base = simulate_data(StandardNSUM(), θ, d; rng = Xoshiro(20))
    # shared local pools produce a residual ICC
    pool = simulate_data(ClusteredNSUM(local_dist = Dirac(0.4), Sbar_dist = Dirac(50.0)), θ, d; rng = Xoshiro(21))
    @test pooled(pool) > 0.03 > abs(pooled(base))
    # a cluster-level degree effect produces a log-degree ICC but cancels out of the residuals
    deg = simulate_data(ClusteredNSUM(community = :none, local_dist = Dirac(0.0), ρd_dist = Dirac(0.25)), θ, d; rng = Xoshiro(22))
    @test logdeg(deg) > 0.1
    @test abs(pooled(deg)) < 0.02
    # interviewer × item effects produce a residual ICC on the response ladder
    intv = simulate_data(seq_enumerate_only(sI_dist = Dirac(0.6), mq_dist = Dirac(0.6), κq_dist = Dirac(20.0)), θ, d; rng = Xoshiro(23))
    @test pooled(intv) > 0.02
    # heaping: estimation-dominated reports with h₅ = h₁₀ = 0.9 heap; with h = 0 they do not
    est = (α0_dist = Dirac(-5.0), sα_dist = Dirac(0.0), β0_dist = Dirac(0.5), ζ_dist = Dirac(1.0))
    θbig = [6.0, 0.5, log(0.01), log(0.002)]
    hh = heaping_profile(simulate_data(SeqRecallNSUM(; est..., h5_dist = Dirac(0.9), h10_dist = Dirac(0.9)), θbig, d; rng = Xoshiro(24)))
    h0 = heaping_profile(simulate_data(SeqRecallNSUM(; est..., h5_dist = Dirac(0.0), h10_dist = Dirac(0.0)), θbig, d; rng = Xoshiro(25)))
    @test hh.heap_index > 3 && hh.share5_10plus > 0.8
    @test 0.5 < h0.heap_index < 1.5
    # concavity: ζ < 1 in the estimation branch bends the reporting curve
    c = concavity(simulate_data(SeqRecallNSUM(; est..., ζ_dist = Dirac(0.6), h5_dist = Dirac(0.0), h10_dist = Dirac(0.0)), θbig, d; rng = Xoshiro(26)); nboot = 49)
    @test c.slope < 0.8
    # visibility: a reporting-curve slope ψ gives concavity ≈ 1 − ψ even when every answer is an
    # enumeration at small counts (the ESPHS regime, where the regime switch cannot)
    dk = toy_design(n = 2400, p_known = exp.(range(log(1e-4), log(0.03); length = 22)), K_hidden = 2,
                    cluster_size = 20)
    θs = [4.2, 0.5, log(0.004), log(0.0002)]
    cv = concavity(simulate_data(seq_enumerate_only(ψ_dist = Dirac(0.55), mq_dist = Dirac(0.7), κq_dist = Dirac(20.0)),
                                 θs, dk; rng = Xoshiro(29)); nboot = 49)
    @test cv.slope ≈ 0.45 atol = 0.08
    c0v = concavity(simulate_data(seq_enumerate_only(mq_dist = Dirac(0.7), κq_dist = Dirac(20.0)), θs, dk; rng = Xoshiro(30)); nboot = 49)
    @test c0v.slope ≈ 1.0 atol = 0.08
    τ = NeuralNSUM.visibility_factors([0.001, 0.01, 0.1], 2; ψ = 0.5, sτ = 0.0, h = log(0.5), e = zeros(3), p_ref = 0.01)
    @test τ ≈ [sqrt(10), 1.0, 0.5 / sqrt(10)]
    # per-population hidden shifts: τ_k = curve · exp(h_k), with no hidden scatter
    mh = SeqRecallNSUM(ψ_dist = Dirac(0.0), sτ_dist = Dirac(1.0), hidden_shift_dist = [Dirac(-1.0), Dirac(0.5)])
    _, latv = simulate_full(mh, θs, sample_nuisance(mh, dk, Xoshiro(33)), dk, Xoshiro(33))
    @test latv.τ[end-1:end] ≈ exp.([-1.0, 0.5])
    @test std(log.(latv.τ[1:22])) > 0.5                     # the known populations keep their scatter
    @test_throws ErrorException sample_nuisance(SeqRecallNSUM(hidden_shift_dist = [Dirac(0.0)]), dk, Xoshiro(1))
    hp = joinpath(@__DIR__, "..", "results", "visibility", "h_prior.csv")
    if isfile(hp)
        vp = visibility_prior(hp)
        @test length(vp) == 4 && all(x -> x isa Normal, vp)
        @test all(std.(visibility_prior(hp; scale = 2)) .≈ 2 .* std.(vp))
    end
    # fatigue: with γ > 0, items asked after a long block of unmodelled items are enumerated less often
    dg = with_design(toy_design(n = 2000, p_known = fill(0.01, 3), K_hidden = 3);
                     position = [1, 2, 3, 200, 201, 202], instrument = vcat(1:3, 100:130, 200:202))
    θg = [5.0, 0.5, log(0.01), log(0.01), log(0.01)]
    fat = SeqRecallNSUM(α0_dist = Dirac(3.0), sα_dist = Dirac(0.0), κ_dist = Dirac(0.0), γ_dist = Dirac(0.5), c0_dist = Dirac(3.0))
    _, lat = simulate_full(fat, θg, sample_nuisance(fat, dg, Xoshiro(27)), dg, Xoshiro(27))
    @test mean(lat.enumerated[:, 1]) > mean(lat.enumerated[:, 4]) + 0.2
    nof = SeqRecallNSUM(α0_dist = Dirac(3.0), sα_dist = Dirac(0.0), κ_dist = Dirac(0.0), γ_dist = Dirac(0.0))
    _, lat0 = simulate_full(nof, θg, sample_nuisance(nof, dg, Xoshiro(28)), dg, Xoshiro(28))
    @test abs(mean(lat0.enumerated[:, 1]) - mean(lat0.enumerated[:, 4])) < 0.03
end

@testset "clustered and sequential recall: reproducibility" begin
    d = toy_design(n = 200, cluster_size = 20)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    for m in (ClusteredNSUM(), ClusteredNSUM(community = :latent), SeqRecallNSUM(), SeqRecallNSUM(community = :latent))
        @test simulate(m, θ, d; rng = Xoshiro(9)) == simulate(m, θ, d; rng = Xoshiro(9))
    end
end

@testset "interviewer decomposition separates cluster from interviewer effects" begin
    # 100 clusters of 20; interviewers sex-matched and crossed with clusters (8 per sex)
    d = toy_design(n = 2000, p_known = collect(range(0.002, 0.03; length = 10)), K_hidden = 2, cluster_size = 20)
    sex = repeat([1, 2], 1000)
    interviewer = [10sex[i] + (d.cluster[i] + (i % 2)) % 8 for i in 1:2000]
    θ = [5.0, 0.5, log(0.01), log(0.002)]
    # shared local pools: a cluster effect, no interviewer effect
    pool = simulate_data(ClusteredNSUM(local_dist = Dirac(0.4), Sbar_dist = Dirac(50.0)), θ, d; rng = Xoshiro(31))
    t = interviewer_decomposition(pool, interviewer; match = sex)
    r = t[t.item .== "pooled_mean", :][1, :]
    @test r.cross_match > 0.03
    @test abs(r.interviewer_only) < 0.01
    # standard NSUM: nothing anywhere
    base = simulate_data(StandardNSUM(), θ, d; rng = Xoshiro(32))
    r0 = interviewer_decomposition(base, interviewer; match = sex)
    r0 = r0[r0.item .== "pooled_mean", :][1, :]
    @test abs(r0.cross_match) < 0.01 && abs(r0.interviewer_only) < 0.01
end

if isdir(joinpath(@__DIR__, "..", "data", "DHS", "RWIQ6AFL"))
    @testset "ESPHS DHS microdata loader" begin
        pub, _ = load_esphs()
        meal, sm = load_esphs_dhs(version = :meal)
        st, _ = load_esphs_dhs(version = :standard)
        @test (meal.design.n, st.design.n) == (2395, 2270)   # after dropping DHS missing codes (99)
        @test nclusters(meal.design) == 130 && meal.design.instrument == ESPHS_INSTRUMENT
        @test all(in(1:2), sm.qsex) && length(unique(sm.qintnum)) == 30
        # the public file is the Meal version: hidden-population means agree
        hb = hidden_block
        @test vec(mean(hb(pub); dims = 1)) ≈ vec(mean(hb(meal); dims = 1)) atol = 0.002
        @test mean(st.Y) > 1.5 * mean(meal.Y)          # the acquaintance definition gives larger counts
        @test maximum(meal.Y) <= 95                     # the instrument top-codes at 95
        # the named-acquaintance module as auxiliary columns (joint model)
        mp, _ = load_esphs_dhs(version = :meal, probe = true)
        @test mp.design.aux_names == PROBE_AUX_NAMES && mp.Y[:, 1:26] == meal.Y
        @test vec(sum(aux_block(mp); dims = 1)) == [1429, 1594, 143, 54, 106, 58, 208, 4, 161, 6, 190]
        ex = load_experiment("seqrecall_latent_probe_esphs_meal_sd25")
        @test ex.model.probe && ex.design.aux_names == PROBE_AUX_NAMES && experiment_data(ex).Y == mp.Y
    end
else
    @info "data/DHS not present: skipping the DHS microdata tests"
end

@testset "ESPHS loader" begin
    data, survey = load_esphs()
    dsg = data.design
    @test (K_known(dsg), K_hidden(dsg)) == (22, 4)
    @test dsg.n == 2405                       # one respondent dropped for a missing `muslim` value
    @test nclusters(dsg) == 130
    @test dsg.position[end-3:end] == [402, 403, 404, 405]
    @test issorted(dsg.position[1:22])
    d0, _ = load_esphs(missing = :zero)
    @test d0.design.n == 2406
    dt, _ = load_esphs(topcode = 30)
    @test maximum(dt.Y) <= 30
    @test dsg.instrument == ESPHS_INSTRUMENT
    o, g = answer_order(dsg)
    @test o == 1:26                       # known columns are already in q-number order
    @test sum(g) == 32                    # q207, q211, q213, then q226 + q302–q329 before q402
    @test g[23] == 29
    sub = esphs_subdesign(500; rng = Xoshiro(1), design = dsg)
    @test sub.n >= 500 && sub.instrument == ESPHS_INSTRUMENT
    @test all(count(==(c), sub.cluster) == count(==(c), dsg.cluster) for c in unique(sub.cluster))
    # leave-one-out: a known population moved to the first hidden column, keeping its question
    j = findfirst(==("priest"), dsg.known_names)
    ho = esphs_holdout(data, "priest")
    @test (K_known(ho.design), K_hidden(ho.design)) == (21, 5)
    @test ho.design.hidden_names == vcat("priest", ESPHS_HIDDEN)
    @test ho.Y[:, 22] == data.Y[:, j] && ho.Y[:, 23:26] == data.Y[:, 23:26]
    @test ho.design.position[22] == ESPHS_QNUM["priest"] && ho.design.p_known == dsg.p_known[setdiff(1:22, j)]
    @test sum(last(answer_order(ho.design))) == 32
    @test esphs_holdout(dsg, "priest").position == ho.design.position
    @test_throws ErrorException esphs_holdout(dsg, "sex.workers")
    # a virtual leave-one-out experiment of the primary follow-up config
    ex = load_experiment("seqrecall_latent_vis_esphs_sd25__loo_priest")
    @test ex.name == "seqrecall_latent_vis_esphs_sd25__loo_priest"
    @test ex.design.hidden_names == ho.design.hidden_names && length(ex.prior.p) == 5
    @test ex.prior.σ_d == Uniform(0.2, 2.5)
    @test ex.model.hidden_shift_dist[1] == Dirac(0.0) && ex.model.hidden_shift_dist[2] isa Normal
    @test experiment_data(ex).Y == ho.Y
    Ysim = simulate_data(ex.model, sample_theta(ex.prior, Xoshiro(9)), ex.design; rng = Xoshiro(10)).Y
    @test size(Ysim) == (2405, 26)
end

@testset "estimator forward pass and coverage helpers" begin
    d = toy_design(n = 60, cluster_size = 10)
    prior = default_sim_prior()
    m = ClusteredNSUM()
    st = pilot_standardisation(m, d, prior; n = 32)
    @test length(st[1]) == summary_dim(ExpertConfig(d)) && all(st[2] .> 0)
    for nested in (true, false)
        est = build_quantile_estimator(d, prior, st; nested, width = 16, h1 = 8, h2 = 8, summary_dim = 8)
        data = simulate_data(m, sample_theta(prior, Xoshiro(1)), d; rng = Xoshiro(1))
        Q = posterior_quantiles(est, data, prior)
        @test size(Q) == (5, length(DEFAULT_PROBS))
        @test all(diff(Q; dims = 2) .>= 0)                          # no quantile crossing
        lo, hi = parameter_bounds(prior)
        @test all(lo .<= Q[:, 1]) && all(Q[:, end] .<= hi)          # stays inside the prior support
    end
    # pooling matrices: within-cluster columns sum to 1, cluster weights sum to 1
    Pc, wc, logm = pooling_matrices(d)
    @test size(Pc) == (60, 6) && all(sum(Pc; dims = 1) .≈ 1) && sum(wc) ≈ 1 && logm ≈ fill(log(10), 1, 6)
    # the nested network is invariant to permuting respondents within a cluster
    est = build_quantile_estimator(d, prior, st; width = 16, h1 = 8, h2 = 8, summary_dim = 8)
    Y = simulate(m, sample_theta(prior, Xoshiro(2)), d; rng = Xoshiro(3))
    perm = vcat([shuffle(Xoshiro(c), ((c - 1) * 10 + 1):(c * 10)) for c in 1:6]...)
    ec = ExpertConfig(d)
    @test est(ard_batch([Y], ec)) ≈ est(ard_batch([Y[perm, :]], ec)) rtol = 1e-4
    # expert summaries are finite even for an all-zero data set
    @test all(isfinite, expert_summaries(ec, zeros(Int, 60, 6)))
    # batches: getobs and ensemble averaging
    b = make_simulator(m, d, prior; rng = Xoshiro(4))(make_sampler(prior; rng = Xoshiro(5))(6))
    @test NeuralNSUM.numobs(b) == 6 && size(NeuralNSUM.getobs(b, 2:3).X, 3) == 2
    @test posterior_quantiles_batch([est, est], b, prior) ≈ posterior_quantiles_batch(est, b, prior)
    @test [x[1] for x in central_levels(DEFAULT_PROBS)] == [0.5, 0.8, 0.9, 0.95]
    # coverage_summary on a perfect toy case
    Θ = randn(Xoshiro(2), 2, 4000)
    Qt = cat([hcat([quantile(Normal(), p) for p in DEFAULT_PROBS], [quantile(Normal(), p) for p in DEFAULT_PROBS])' for _ in 1:4000]...; dims = 3)
    cs = coverage_summary(Θ, Qt, DEFAULT_PROBS)
    @test all(abs.(cs.coverage .- cs.level) .< 4 .* cs.mc_se .+ 0.01)
    # NPE on the frozen NBE summary: the summary gets no gradient
    npe = build_npe(est; num_coupling_layers = 2)
    @test npe isa NeuralNSUM.NeuralEstimators.PosteriorEstimator
    U = make_sampler(prior; rng = Xoshiro(5))(6)
    g = Flux.gradient(n -> -sum(n((b, U))), npe)[1]
    @test g.network.layers[1] === nothing && g.network.layers[2] !== nothing
    dr = posterior_draws(npe, b, prior, 20)
    @test length(dr) == 6 && size(dr[1]) == (5, 20)
    # SBC and TARP: θ ~ N(0, I), x = θ + ε, exact posterior N(x/2, I/2) is calibrated. (N(x, I) is only
    # marginally calibrated: SBC is uniform, but TARP rightly rejects it.)
    Θs = randn(Xoshiro(6), 2, 500)
    Xs = Θs .+ randn(Xoshiro(7), 2, 500)
    post = [Xs[:, j] ./ 2 .+ sqrt(0.5) .* randn(Xoshiro(2 * 10^6 + j), 2, 200) for j in 1:500]
    flatpost = [Xs[:, j] .+ randn(Xoshiro(2 * 10^6 + j), 2, 200) for j in 1:500]
    @test tarp(Θs, flatpost; rng = Xoshiro(8)).max_dev > 0.1
    @test all(sbc_uniformity(sbc_ranks(Θs, post), 200).p .> 0.001)
    @test tarp(Θs, post; rng = Xoshiro(8)).max_dev < 1.36 / sqrt(500) + 0.02
    overconf = [Xs[:, j] ./ 2 .+ 0.2 .* randn(Xoshiro(3 * 10^6 + j), 2, 200) for j in 1:500]
    @test minimum(sbc_uniformity(sbc_ranks(Θs, overconf), 200).p) < 1e-6
end

@testset "OOD reference: calibrated in distribution, flags outliers" begin
    T = randn(Xoshiro(1), 5, 2000) .* [1, 2, 3, 1, 1]
    ref = ood_reference(T)
    fresh = randn(Xoshiro(2), 5, 1000) .* [1, 2, 3, 1, 1]
    pct = ood_percentile(ref, fresh)
    @test abs(mean(pct) - 0.5) < 0.05                 # uniform for in-distribution data
    @test mean(pct .> 0.99) < 0.03
    @test ood_percentile(ref, [0.0, 0, 0, 0, 0]) < 0.05
    @test ood_percentile(ref, [8.0, 0, 0, 0, 0]) > 0.99
    @test_throws ErrorException ood_reference(randn(5, 10))
end

@testset "prefetcher: same stream as plain simulation, separate validation, errors surface" begin
    d = toy_design(n = 60, cluster_size = 10)
    prior = default_sim_prior()
    m = ClusteredNSUM()
    pf = Prefetcher(m, d, prior; seed = 11, batchsize = 8, capacity = 2)
    rng = Xoshiro(11)
    s, sim = make_sampler(prior; rng), make_simulator(m, d, prior; rng)
    for r in 1:3
        r == 2 && (Uv = pf.sampler(20); bv = pf.simulator(Uv); @test NeuralNSUM.numobs(bv) == 20)  # validation call
        U = pf.sampler(8); b = pf.simulator(U)
        U0 = s(8); b0 = sim(U0)
        @test U == U0 && b.X == b0.X && b.S == b0.S
    end
    stop!(pf)
    @test istaskdone(pf.task)
    # a simulator error in the producer is re-raised in the consumer instead of hanging
    bad = Prefetcher(m, d, NSUMPrior(Uniform(5, 6), Uniform(0.3, 1), [PrevalencePrior(Beta(1, 100))]);
                     seed = 1, batchsize = 4)
    @test_throws Exception bad.sampler(4)
    stop!(bad)
end


@testset "fast binomial sampler matches the exact pmf" begin
    rng = Xoshiro(2024)
    N = 100_000
    for (n, p) in [(1, 0.3), (40, 0.02), (300, 0.01), (2000, 0.004), (25, 0.39), (12, 0.83), (900, 0.9995), (3000, 0.05)]
        x = [NeuralNSUM._rbinom_fast(rng, n, p) for _ in 1:N]
        @test all(0 .<= x .<= n)
        dist = Binomial(n, p)
        lo, hi = Int(quantile(dist, 1e-6)), Int(quantile(dist, 1 - 1e-6))
        e = pdf.(dist, lo:hi) .* N
        o = [count(==(k), x) for k in lo:hi]
        keep = e .>= 5                        # χ² goodness of fit over the well-populated cells
        chi = sum((o[keep] .- e[keep]) .^ 2 ./ e[keep])
        @test ccdf(Chisq(count(keep) - 1), chi) > 1e-4
    end
    @test NeuralNSUM._rbinom_fast(rng, 0, 0.3) == 0
    @test NeuralNSUM._rbinom_fast(rng, 7, 0.0) == 0
    @test NeuralNSUM._rbinom_fast(rng, 7, 1.0) == 7
end

@testset "lookup tables and caches give the exact values" begin
    @test all(NeuralNSUM._log1p_int(x) === log1p(x) for x in [0:5000; 10^6])
    c = fill(NaN, NeuralNSUM._POW_CACHE_N)
    for ζ in (0.4, 0.73, 1.0), x in [0, 1, 7, 1023, 1024, 50_000, 7]
        @test NeuralNSUM._pow_cached!(c, x, ζ) === x^ζ
        fill!(c, NaN)
    end
    d = toy_design(n = 60, cluster_size = 10)
    dc = NeuralNSUM._design_consts(d)
    @test (dc.cid, dc.sizes) == NeuralNSUM.cluster_index(d)
    @test (dc.order, dc.gaps) == NeuralNSUM.answer_order(d)
    @test NeuralNSUM._design_consts(d) === dc                     # computed once per design
    @test sort(reduce(vcat, dc.byc)) == 1:60 && all(dc.cid[i] == c for c in eachindex(dc.byc) for i in dc.byc[c])
end

@testset "SeqRecall fast_binomial: exact draws unchanged by default" begin
    d = toy_design(n = 60, cluster_size = 10)
    θ = vcat(5.0, 0.6, fill(0.01, K_hidden(d)))
    @test simulate(SeqRecallNSUM(), θ, d; rng = Xoshiro(1)) == simulate(SeqRecallNSUM(fast_binomial = false), θ, d; rng = Xoshiro(1))
    @test size(simulate(SeqRecallNSUM(fast_binomial = true), θ, d; rng = Xoshiro(1))) == (60, K_total(d))
end

@testset "SeqRecall with latent communities: nesting, estimand, signatures" begin
    d = toy_design(n = 4000, p_known = collect(range(0.002, 0.03; length = 10)), K_hidden = 2, cluster_size = 20)
    θ = [4.5, 0.5, log(0.01), log(0.002)]
    vis0 = (ψ_dist = Dirac(0.0), sτ_dist = Dirac(0.0))
    @test model_name(SeqRecallNSUM(community = :latent)) == "seqrecall_latent"
    @test model_name(SeqRecallNSUM()) == "seqrecall"
    @test_throws ErrorException sample_nuisance(SeqRecallNSUM(community = :blocks), d, Xoshiro(1))
    # :none draws no community nuisances: the rng ends in the same state as before they existed
    r1 = Xoshiro(2); r2 = Xoshiro(2)
    η0 = sample_nuisance(SeqRecallNSUM(), d, r1)
    @test !haskey(η0, :ω) && rand(r1) == (NeuralNSUM._seqrecall_nuisance(SeqRecallNSUM(), d, r2); rand(r2))
    # nesting: a = 0 and ρ_d = 0 give exactly the model without communities (same η, same stream)
    mc = SeqRecallNSUM(; community = :latent, a_dist = Dirac(0.0), ρd_dist = Dirac(0.0), fast_binomial = true)
    ηc = sample_nuisance(mc, d, Xoshiro(3))
    Yc, latc = simulate_full(mc, θ, ηc, d, Xoshiro(4))
    Yn, latn = simulate_full(SeqRecallNSUM(fast_binomial = true), θ, ηc, d, Xoshiro(4))
    @test Yc == Yn && latc.d == latn.d && all(==(1.0), latc.r)
    # estimand: the exposure multipliers average to 1 over respondents, so E[x_ik] = E[d] p_k τ_k,
    # and log d stays N(μ_d, σ_d²) marginally with a cluster-level degree effect
    m = SeqRecallNSUM(; community = :latent, a_dist = Dirac(0.9), ℓ_dist = Dirac(0.5), ρd_dist = Dirac(0.25), vis0...)
    η = sample_nuisance(m, d, Xoshiro(5))
    _, lat = simulate_full(m, θ, η, d, Xoshiro(6))
    @test vec(sum(η.π .* lat.r; dims = 1)) ≈ ones(K_total(d)) atol = 1e-8
    @test std(lat.r[:, 1]) > 0.3                                  # real community structure
    lds = Float64[]; ratio = zeros(K_total(d))
    for s in 1:40
        ηs = sample_nuisance(m, d, Xoshiro(100 + s))
        _, ls = simulate_full(m, θ, ηs, d, Xoshiro(200 + s))
        append!(lds, log.(ls.d))
        ratio .+= vec(mean(ls.x; dims = 1)) ./ (exp(θ[1] + θ[2]^2 / 2) .* vcat(d.p_known, exp.(θ[3:end]))) ./ 40
    end
    @test mean(lds) ≈ θ[1] atol = 0.03
    @test std(lds) ≈ θ[2] atol = 0.03
    @test ratio ≈ ones(K_total(d)) rtol = 0.08
    # signatures: shared community exposure produces a residual ICC and cross-population
    # correlation structure that the model without communities does not
    pooled(data) = (t = cluster_icc(data; nperm = 9, rng = Xoshiro(1)); t.icc[t.item .== "pooled_mean"][1])
    en = (α0_dist = Dirac(Inf), sα_dist = Dirac(0.0), κ_dist = Dirac(0.0), γ_dist = Dirac(0.0), sI_dist = Dirac(0.0),
          mq_dist = Dirac(0.7), κq_dist = Dirac(20.0), vis0...)
    with = simulate_data(SeqRecallNSUM(; en..., community = :latent, a_dist = Dirac(0.9), ℓ_dist = Dirac(0.5)), θ, d; rng = Xoshiro(7))
    without = simulate_data(SeqRecallNSUM(; en...), θ, d; rng = Xoshiro(8))
    @test pooled(with) > 0.03 > abs(pooled(without))
    @test signature_statistics(with).sd_offdiag_cor > 1.5 * signature_statistics(without).sd_offdiag_cor
    # config: community and the visibility scatter bound
    mm = NeuralNSUM.model_from_config(Dict("type" => "SeqRecallNSUM", "community" => "latent", "stau_max" => 1.5))
    @test mm.community === :latent && mm.sτ_dist == Uniform(0.0, 1.5)
end

@testset "follow-up configs: fixed parameters, σ_d prior, gap fatigue, held-out visibility" begin
    # [model.fix] sets Dirac priors, through aliases or field names; unknown names error
    mf = NeuralNSUM.model_from_config(Dict("type" => "SeqRecallNSUM", "community" => "latent",
                                           "fix" => Dict("a" => 0.0, "rho_d" => 0, "kappa_q" => Inf, "mq" => 1.0, "sI" => 0.0)))
    @test mf.a_dist == Dirac(0.0) && mf.ρd_dist == Dirac(0.0) && mf.κq_dist == Dirac(Inf) &&
          mf.mq_dist == Dirac(1.0) && mf.sI_dist == Dirac(0.0) && mf.ψ_dist == Uniform(0.0, 0.8)
    @test_throws ErrorException NeuralNSUM.model_from_config(Dict("type" => "SeqRecallNSUM", "fix" => Dict("nonsense" => 1)))
    # the wider σ_d prior
    @test esphs_sim_prior(4; sigma_d = (0.2, 2.5)).σ_d == Uniform(0.2, 2.5)
    @test esphs_sim_prior(4).σ_d == Uniform(0.2, 1.2)
    d = toy_design(n = 300, p_known = collect(range(0.002, 0.03; length = 6)), K_hidden = 2, cluster_size = 15)
    θ = [4.0, 0.6, log(0.01), log(0.003)]
    # gap fatigue off changes nothing when unmodelled items carry no fatigue anyway (γ = 0) ...
    dg = ARDDesign(d.n, d.p_known, d.known_names, d.hidden_names, d.cluster, d.region, d.weights,
                   [1, 2, 3, 4, 5, 6, 40, 41], 1e7, vcat(1:6, 10:39, 40:41))
    g0 = (γ_dist = Dirac(0.0), fast_binomial = true)
    @test simulate_data(SeqRecallNSUM(; g0...), θ, dg; rng = Xoshiro(1)).Y ==
          simulate_data(SeqRecallNSUM(; g0..., gap_fatigue = false), θ, dg; rng = Xoshiro(1)).Y
    # ... and with strong fatigue the 30 unmodelled items before the hidden block make estimation commoner there
    strong = (γ_dist = Dirac(0.5), c0_dist = Dirac(5.0), α0_dist = Dirac(2.0), sα_dist = Dirac(0.0), fast_binomial = true)
    η = sample_nuisance(SeqRecallNSUM(; strong...), dg, Xoshiro(2))
    _, on = simulate_full(SeqRecallNSUM(; strong...), θ, η, dg, Xoshiro(3))
    _, off = simulate_full(SeqRecallNSUM(; strong..., gap_fatigue = false), θ, η, dg, Xoshiro(3))
    @test mean(on.enumerated[:, 7:8]) < mean(off.enumerated[:, 7:8])
    # a Dirac(0) entry in a vector visibility prior gets the known populations' scatter;
    # vectors without one keep the old stream (hidden e_k = 0, nothing extra drawn)
    vh = [Dirac(0.0), Normal(-0.8, 0.6)]
    e = NeuralNSUM._visibility_scatter(Xoshiro(4), vh, d)
    @test e[K_known(d) + 1] != 0 && e[K_known(d) + 2] == 0
    @test e[1:K_known(d)] == NeuralNSUM._visibility_scatter(Xoshiro(4), [Normal(), Normal()], d)[1:K_known(d)]
    r1 = Xoshiro(5); r2 = Xoshiro(5)
    NeuralNSUM._visibility_scatter(r1, [Normal(), Normal()], d); randn(r2, K_known(d))
    @test rand(r1) == rand(r2)
    @test visibility_prior(; populations = ["priest", "sex.workers"], heldout_zero = true)[1] == Dirac(0.0)
    @test_throws ErrorException visibility_prior(; populations = ["priest"])
    vp = visibility_prior(; pooled = ["msm", "idu"])
    @test vp[1] == visibility_prior()[1] && vp[2] != visibility_prior()[2] && vp[2] == vp[3]
end

@testset "joint model: named-acquaintance module as auxiliary columns" begin
    d0 = esphs_subdesign(300; rng = Xoshiro(5))
    d = with_design(d0; aux_names = PROBE_AUX_NAMES)
    @test K_aux(d) == 11 && n_columns(d) == K_total(d) + 11 && K_total(d) == K_total(d0)
    hs = [Uniform(-6.0, 2.0) for _ in 1:4]
    m1 = SeqRecallNSUM(community = :latent, probe = true, hidden_shift_dist = hs, fast_binomial = true)
    m0 = SeqRecallNSUM(community = :latent, hidden_shift_dist = hs, fast_binomial = true)
    θ = [4.5, 1.0, log(0.005), log(0.001), log(0.001), log(0.006)]
    Y1 = simulate(m1, θ, d; rng = Xoshiro(11)); Y0 = simulate(m0, θ, d0; rng = Xoshiro(11))
    @test size(Y1) == (d.n, 37) && Y1[:, 1:K_total(d)] == Y0        # the module leaves the ARD columns unchanged
    @test model_name(m1) == "seqrecall_latent_probe"
    A = Y1[:, (K_total(d) + 1):end]
    @test all(0 .<= A[:, 1] .<= 2) && all(0 .<= A[:, 2] .<= 2) && all(A[:, 3] .<= A[:, 1])
    nA = [A[:, 1], A[:, 2], A[:, 2], A[:, 1] .+ A[:, 2]]             # sex workers, clients, MSM, IDU
    @test all(all(A[:, 2 + 2t] .+ A[:, 3 + 2t] .<= nA[t]) for t in 1:4)
    @test_throws ErrorException simulate(m0, θ, d; rng = Xoshiro(1))  # an aux design needs probe = true
    @test_throws ErrorException simulate(m1, θ, d0; rng = Xoshiro(1)) # and probe = true needs the aux columns
    # simulate_full with an explicit η is reproducible and includes the module's nuisances
    η = sample_nuisance(m1, d, Xoshiro(2))
    @test haskey(η, :probe) && length(η.probe.β) == 4
    @test first(simulate_full(m1, θ, η, d, Xoshiro(3))) == first(simulate_full(m1, θ, η, d, Xoshiro(3)))
    # the yes probability: closed form at β = 0 and ω = 0, and the simulated yes share
    p = vcat(d.p_known, exp.(θ[3:end]))
    ηf = merge(η, (; probe = merge(η.probe, (; β = zeros(4), ω = 0.0, πs = 0.2, qF = 0.05, qM = 0.05, κ = fill(0.1, 4)))))
    ν = probe_yes_probabilities(ηf, d, p)
    js = findfirst(==("woman.smoke"), d.known_names)
    @test ν[1] ≈ 0.2 * p[K_known(d) + 1] / p[js]                    # sex workers: women, same sex as the anchor
    big = with_design(esphs_design(); aux_names = PROBE_AUX_NAMES)
    θb = [5.5, 0.5, log(0.02), log(0.01), log(0.01), log(0.02)]
    ηb = merge(sample_nuisance(m1, big, Xoshiro(4)), (; probe = ηf.probe))
    pb = vcat(big.p_known, exp.(θb[3:end]))
    νb = probe_yes_probabilities(ηb, big, pb)
    Yb = first(simulate_full(m1, θb, ηb, big, Xoshiro(5)))
    Ab = Yb[:, (K_total(big) + 1):end]
    asked = sum(Ab[:, 1]) - sum(Ab[:, 5])                            # named women without a don't know
    share = sum(Ab[:, 4]) / asked
    @test abs(share - νb[1]) < 4 * sqrt(νb[1] * (1 - νb[1]) / asked)
    @test abs(sum(Ab[:, 5]) / sum(Ab[:, 1]) - 0.1) < 4 * sqrt(0.09 / sum(Ab[:, 1]))
    # features: the ARD summaries are unchanged and each auxiliary column adds one
    ec = ExpertConfig(d); ec0 = ExpertConfig(d0)
    s1 = expert_summaries(ec, Y1); s0 = expert_summaries(ec0, Y0)
    @test length(s1) == length(s0) + 11 && s1[1:length(s0)] == s0
    @test expert_names(ec)[end] == "log_mean_aux11"
    # the network takes the extra per-respondent inputs
    prior = esphs_sim_prior(4; sigma_d = (0.2, 2.5))
    st = pilot_standardisation(m1, d, prior; n = 16)
    est = build_quantile_estimator(d, prior, st; width = 16, h1 = 8, h2 = 8, summary_dim = 8)
    Q = posterior_quantiles(est, ARDData(Y1, d), prior)
    @test size(Q) == (6, length(DEFAULT_PROBS)) && all(diff(Q; dims = 2) .>= 0)
    # config: the uniform hidden shift and the cross-arm prior
    mu = NeuralNSUM.model_from_config(Dict("type" => "SeqRecallNSUM", "probe" => true, "hidden_shift" => "uniform",
                                "h_bounds" => [-5.0, 1.0]))
    @test mu.probe && mu.hidden_shift_dist == [Uniform(-5.0, 1.0) for _ in 1:4]
    mc = NeuralNSUM.model_from_config(Dict("type" => "SeqRecallNSUM", "hidden_shift" => "visibility_prior_cross_arm"))
    @test mc.hidden_shift_dist isa Vector{<:Normal} && mc.hidden_shift_dist != visibility_prior()
end

@testset "fused simulation and features agree with simulate + ard_batch" begin
    for (m, d) in [(StandardNSUM(), toy_design(n = 80, cluster_size = 10)),
                   (ClusteredNSUM(), toy_design(n = 80, cluster_size = 10)),
                   (SeqRecallNSUM(fast_binomial = true), toy_design(n = 80, cluster_size = 10)),
                   (SeqRecallNSUM(fast_binomial = true, community = :latent), toy_design(n = 80, cluster_size = 10))]
        prior = default_sim_prior()
        rng = Xoshiro(3)
        U = make_sampler(prior; rng)(9)
        seeds_rng = copy(rng)
        b = make_simulator(m, d, prior; rng)(U)
        Θ = NeuralNSUM.from_unbounded(NeuralNSUM.BoundedTransform(prior), Float64.(U))
        seeds = rand(seeds_rng, UInt64, 9)
        Ys = [simulate(m, Θ[:, j], d; rng = Xoshiro(seeds[j])) for j in 1:9]
        b0 = ard_batch(Ys, NeuralNSUM.ExpertConfig(d))
        @test b.X == b0.X && b.S == b0.S
        @test b.X == log1p.(Float32.(permutedims(cat(Ys...; dims = 3), (2, 1, 3))))
        # a second call reuses the pooled buffers and still matches plain simulation
        rng2 = Xoshiro(5); sim2 = make_simulator(m, d, prior; rng = rng2)
        sim2(U)
        ref = copy(rng2); b2 = sim2(U)
        seeds2 = rand(ref, UInt64, 9)
        b20 = ard_batch([simulate(m, Θ[:, j], d; rng = Xoshiro(seeds2[j])) for j in 1:9], NeuralNSUM.ExpertConfig(d))
        @test b2.X == b20.X && b2.S == b20.S
    end
end

@testset "SeqRecall exact likelihood: recursion and simulator agree" begin
    n = 200_000
    pk = [0.02, 0.1, 0.4]
    # instrument gaps (unmodelled items 3, 5, 6) exercise the fatigue offset
    des = ARDDesign(n, pk, ["a", "b", "c"], ["h"], ones(Int, n), ones(Int, n), ones(n), [1, 2, 4, 7], 1e7, collect(1:7))
    order, gaps = answer_order(des); G = cumsum(gaps)
    @test G == [0, 0, 1, 3]
    m = SeqRecallNSUM()
    v = [0.5 -0.4 0.2 1.0]
    # no between-respondent heterogeneity, so every respondent has the same statics
    η = (; mq = 0.7, κq = Inf, α0 = 1.0, sα = 0.0, κ = 0.8, γ = 0.3, c0 = 2.0, β0 = -0.3, sβ = 0.0, ζ = 0.8,
           sε = 0.4, h5 = 0.6, h10 = 0.7, sI = 0.3, v = v, ψ = 0.0, sτ = 0.0, h = zeros(1), e = zeros(4))
    θ = [log(20.0), 1e-12, log(0.05)]
    Y, _ = simulate_full(m, θ, η, des, Xoshiro(1))
    p = vcat(pk, 0.05); lq = log(0.7 / 0.3)
    cells = [(20.0 * p[k], lq + η.sI * v[1, k], η.β0 + η.sI * v[1, k]) for k in order]
    rp = (η.α0, η.κ, η.γ, η.ζ, η.sε, η.h5, η.h10, m.t5, m.t10)
    # the (m, s) recursion equals the sum over all 2^K regime paths
    @test maximum(abs(SRExact.respondent_loglik(Y[i, order], G, η.c0, cells, rp) -
                      SRExact.respondent_loglik_brute(Y[i, order], G, η.c0, cells, rp)) for i in 1:50) < 1e-10
    # heaping: the closed form sums to 1 over y
    @test sum(SRExact.heap_prob(y, log(12.0), 0.5; h5 = 0.6, h10 = 0.7, t5 = 5.0, t10 = 10.0) for y in 0:400) ≈ 1 atol = 1e-10
    # exact pattern probabilities match the simulator's frequencies
    cnt = Dict{Vector{Int}, Int}()
    for i in 1:n
        y = Y[i, order]; cnt[y] = get(cnt, y, 0) + 1
    end
    X2 = 0.0; df = 0
    for (y, c) in cnt
        e = n * exp(SRExact.respondent_loglik(y, G, η.c0, cells, rp))
        e < 50 && continue
        X2 += (c - e)^2 / e; df += 1
    end
    @test df > 100
    @test ccdf(Chisq(df - 1), X2) > 0.001
end

if RUN_TRAIN
    @testset "tiny training run reduces the quantile loss" begin
        d = toy_design(n = 100, cluster_size = 10)
        prior = default_sim_prior()
        m = StandardNSUM()
        st = pilot_standardisation(m, d, prior; n = 64)
        est = build_quantile_estimator(d, prior, st; width = 32, h1 = 16, h2 = 16, summary_dim = 16)
        U = make_sampler(prior; rng = Xoshiro(6))(200)
        b = make_simulator(m, d, prior; rng = Xoshiro(5))(U)
        τ = est.probs
        before = quantileloss(est(b), U, τ)
        est0 = deepcopy(est)
        est = train_quantile_estimator(est, m, d, prior; seed = 3, K = 500, K_val = 100,
                                       epochs = 5, use_gpu = false, verbose = false)       # prefetching (default)
        after = quantileloss(est(b), U, τ)
        @test after < before
        est0 = train_quantile_estimator(est0, m, d, prior; seed = 3, K = 500, K_val = 100, prefetch = 0,
                                        epochs = 2, use_gpu = false, verbose = false)      # plain path still works
        @test quantileloss(est0(b), U, τ) < before
    end
end

end
