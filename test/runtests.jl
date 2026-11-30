using NeuralNSUM, Test, Random, Statistics, Distributions, LinearAlgebra
using NeuralNSUM: split_theta, block_prevalences, _fwd, _inv
using NeuralEstimators: quantileloss

const RUN_TRAIN = get(ENV, "NEURALNSUM_TEST_TRAIN", "1") == "1"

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
    @test s1 == s2
end

@testset "marginal prevalence is preserved (estimand fix)" begin
    d = toy_design(n = 400)
    θ = [5.5, 0.6, log(0.02), log(0.005), log(0.001)]
    p = vcat(d.p_known, exp.(θ[3:end]))
    for m in (StandardNSUM(), StandardNSUM(count = :poisson),
              SBMNSUM(λ_dist = Uniform(0.85, 0.9)),
              SBMNSUM(λ_dist = Uniform(0.85, 0.9), known_structure = false),
              LatentSpaceNSUM(), LatentSpaceNSUM(known_structure = true))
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
end

@testset "estimator forward pass and coverage helpers" begin
    d = toy_design(n = 50)
    prior = default_sim_prior()
    est = build_quantile_estimator(d, prior; inner_width = 16, encoding_dim = 8, outer_width = 16)
    data = simulate_data(StandardNSUM(), sample_theta(prior, Xoshiro(1)), d; rng = Xoshiro(1))
    Q = posterior_quantiles(est, data, prior)
    @test size(Q) == (5, length(DEFAULT_PROBS))
    @test all(diff(Q; dims = 2) .>= 0)                          # no quantile crossing
    lo, hi = parameter_bounds(prior)
    @test all(lo .<= Q[:, 1]) && all(Q[:, end] .<= hi)          # stays inside the prior support
    @test [x[1] for x in central_levels(DEFAULT_PROBS)] == [0.5, 0.8, 0.9, 0.95]
    # coverage_summary on a perfect toy case
    Θ = randn(Xoshiro(2), 2, 4000)
    Qt = cat([hcat([quantile(Normal(), p) for p in DEFAULT_PROBS], [quantile(Normal(), p) for p in DEFAULT_PROBS])' for _ in 1:4000]...; dims = 3)
    cs = coverage_summary(Θ, Qt, DEFAULT_PROBS)
    @test all(abs.(cs.coverage .- cs.level) .< 4 .* cs.mc_se .+ 0.01)
    # NPE builds
    npe = build_posterior_estimator(d, prior; inner_width = 16, encoding_dim = 8, outer_width = 16)
    @test npe isa NeuralNSUM.NeuralEstimators.PosteriorEstimator
end

if RUN_TRAIN
    @testset "tiny training run reduces the quantile loss" begin
        d = toy_design(n = 100)
        prior = default_sim_prior()
        est = build_quantile_estimator(d, prior; inner_width = 32, encoding_dim = 16, outer_width = 32)
        Zs = make_simulator(StandardNSUM(), d, prior; rng = Xoshiro(5))(make_sampler(prior; rng = Xoshiro(6))(200))
        U = make_sampler(prior; rng = Xoshiro(6))(200)
        τ = est.probs
        before = quantileloss(est(Zs), U, τ)
        est = train_quantile_estimator(est, StandardNSUM(), d, prior; seed = 3, K = 500,
                                       epochs = 5, use_gpu = false, verbose = false)
        after = quantileloss(est(Zs), U, τ)
        @test after < before
    end
end

end
