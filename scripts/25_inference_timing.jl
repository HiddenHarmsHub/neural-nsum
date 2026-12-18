# Inference time for one survey at the ESPHS design, on the CPU: the hand-crafted summaries,
# the NBE ensemble's posterior quantiles and 4,000 joint draws from the NPE ensemble. Every ESPHS
# config has the same network, so one config with trained members stands for all of them.
#
#   julia --project=. -t 8 scripts/25_inference_timing.jl [config]   (default: seqrecall_vis_esphs)
#
# Output: results/timing/inference_timing.csv (median and minimum of 10 timed repetitions after a warm-up).

using NeuralNSUM, Statistics, DataFrames
cfg = isempty(ARGS) ? "seqrecall_vis_esphs" : ARGS[1]
ex = load_experiment(cfg)
nbes, npes = load_members(ex)
data = experiment_data(ex)
const REPS = 10

function timeit(f)
    f()                                    # warm-up (compilation)
    t = [(@elapsed f()) for _ in 1:REPS]
    (median = median(t), minimum = minimum(t))
end
rows = NamedTuple[]
b = ard_batch(data)
for (step, f) in [("hand-crafted summaries", () -> ard_batch(data)),
                  ("NBE ensemble quantiles", () -> posterior_quantiles_batch(nbes, b, ex.prior; use_gpu = false)),
                  ("NPE ensemble, 4000 draws", () -> posterior_draws(npes, b, ex.prior, 4000; use_gpu = false))]
    t = timeit(f)
    push!(rows, (config = cfg, step = step, members = step == "NPE ensemble, 4000 draws" ? length(npes) : length(nbes),
                 threads = Threads.nthreads(), median_s = t.median, min_s = t.minimum))
    println(rows[end])
end
mkpath(joinpath(@__DIR__, "..", "results", "timing"))
write_results(joinpath(@__DIR__, "..", "results", "timing", "inference_timing.csv"), DataFrame(rows))
