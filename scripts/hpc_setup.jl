# Environment setup and GPU check for the HPC (called by slurm/instantiate.sbatch).
#
#   julia --project=. scripts/hpc_setup.jl setup   # instantiate, pin CUDA 12.6, precompile
#   julia --project=. scripts/hpc_setup.jl check   # CUDA info + GPU forward/backward test
#
# The two steps must run in separate Julia processes: the CUDA runtime
# preference takes effect only on restart. The preference is written to
# LocalPreferences.toml (gitignored, machine-specific).

mode = isempty(ARGS) ? "check" : ARGS[1]
VERSION == v"1.12.2" || @warn "Julia $VERSION; the Manifest was resolved with 1.12.2"

if mode == "setup"
    using Pkg
    Pkg.instantiate()
    using CUDA
    if get(ENV, "CUDA_LOCAL_TOOLKIT", "0") == "1"
        CUDA.set_runtime_version!(v"12.6"; local_toolkit = true)
        println("CUDA.jl set to use the local CUDA 12.6 toolkit (load the CUDA/12.6.0 module in slurm/env.sh)")
    else
        CUDA.set_runtime_version!(v"12.6")
        println("CUDA.jl set to the CUDA 12.6 runtime artifact")
    end
    Pkg.precompile()
    println("Setup done. Now run: julia --project=. scripts/hpc_setup.jl check (on a GPU node)")

elseif mode == "check"
    using CUDA, NeuralNSUM, Random, Flux, Statistics
    using NeuralEstimators: quantileloss
    if !CUDA.functional()
        println("No functional GPU here: skipping the GPU test. (Expected on a login node.)")
        exit(0)
    end
    CUDA.versioninfo()
    use_cuda!()
    println("\nGPU test: summary network, NBE and NPE on a clustered toy design")
    d = toy_design(n = 400, cluster_size = 20)
    prior = default_sim_prior()
    m = ClusteredNSUM()
    st = pilot_standardisation(m, d, prior; n = 64)
    Random.seed!(1)
    nbe = build_quantile_estimator(d, prior, st; width = 64, h1 = 32, h2 = 32, summary_dim = 32)
    U = make_sampler(prior; rng = Xoshiro(1))(64)
    b = make_simulator(m, d, prior; rng = Xoshiro(2))(U)
    cpu_out = nbe(b)
    g_nbe, g_b, g_U = gpu(nbe), gpu(b), gpu(U)
    # without this, a no-op gpu() compares the CPU with itself and the check passes vacuously
    on_gpu = g_b.X isa CuArray && g_U isa CuArray && g_nbe.network[1].Pc isa CuArray &&
             all(x -> x isa CuArray, filter(x -> x isa AbstractArray, collect(Flux.Functors.fleaves(g_nbe))))
    println("  arrays on the GPU: ", on_gpu)
    gpu_out = cpu(g_nbe(g_b))
    println("  NBE forward, max |GPU − CPU| = ", maximum(abs.(gpu_out .- cpu_out)))
    l, gr = Flux.withgradient(e -> quantileloss(e(g_b), g_U, e.probs), g_nbe)
    println("  NBE gradient on GPU: loss = $l, gradient finite = ",
            all(x -> all(isfinite, x), filter(x -> x isa AbstractArray, collect(Flux.Functors.fleaves(gr[1])))))
    npe = build_npe(nbe; num_coupling_layers = 2)
    g_npe = gpu(npe)
    ld = cpu(g_npe((g_b, g_U)))
    println("  NPE log density on GPU: finite = ", all(isfinite, ld))
    dr = posterior_draws(npe, b, prior, 100; use_gpu = true)
    println("  NPE draws via GPU: ", length(dr), " × ", size(dr[1]))
    # (CUDA.@elapsed cannot be used here: macros expand before `using CUDA` runs)
    t = @elapsed begin
        for _ in 1:20
            Flux.withgradient(e -> quantileloss(e(g_b), g_U, e.probs), g_nbe)
        end
        CUDA.synchronize()
    end
    println("  20 NBE gradient steps (batch 64, n = 400): $(round(t; digits = 2)) s")
    ok = on_gpu && maximum(abs.(gpu_out .- cpu_out)) < 1e-3 && all(isfinite, ld)
    println(ok ? "\nGPU check PASSED" : "\nGPU check FAILED")
    exit(ok ? 0 : 1)
else
    error("mode must be setup or check")
end
