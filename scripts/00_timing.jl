# Time per simulated data set, for each model, at the toy design and the ESPHS design.
# This sets the feasible on-the-fly training budget.
#   julia --project=. -t 8 scripts/00_timing.jl
using NeuralNSUM, Random, Statistics, DataFrames, Distributions

esphs, _ = load_esphs()
prior_toy = default_sim_prior()
prior_rw = NSUMPrior(Uniform(3, 5), Uniform(0.5, 2.5),
                     [PrevalencePrior(Uniform(-5, -1.5), :log10p) for _ in 1:4])
designs = [("toy n=500", toy_design(), prior_toy), ("ESPHS n=$(esphs.design.n)", esphs.design, prior_rw)]
models = [StandardNSUM(), StandardNSUM(count = :poisson), SBMNSUM(), LatentSpaceNSUM(), RecallSubsetNSUM()]
rows = NamedTuple[]
for (dname, design, prior) in designs, m in models
    rng = Xoshiro(1)
    sim = make_simulator(m, design, prior; rng)
    U = make_sampler(prior; rng)(8); sim(U)                  # warm up
    U = make_sampler(prior; rng)(256)
    t = @elapsed sim(U)
    push!(rows, (design = dname, model = model_name(m), ms_per_dataset = 1000t / 256,
                 datasets_per_hour_threaded = round(Int, 3600 / (t / 256)), threads = Threads.nthreads()))
end
df = DataFrame(rows); show(df; allrows = true); println()
write_results(joinpath(@__DIR__, "..", "results", "timing", "simulation_timing.csv"), df; seed = 1)
