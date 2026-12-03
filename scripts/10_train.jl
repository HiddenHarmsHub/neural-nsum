# Train one ensemble member of an experiment: the NBE (bounded quantile
# estimator, end to end), then the NPE (normalising flow on the NBE's frozen
# summary network).
#
#   julia --project=. -t 16 scripts/10_train.jl <config> <member>
#   e.g.  julia --project=. -t 8 scripts/10_train.jl test 1
#
# On the HPC: slurm/train.sbatch runs one member per array task on one A100.
# The GPU is used automatically when CUDA is functional (USE_GPU=0 forces CPU).
#
# Outputs (output/ is gitignored):
#   output/models/<config>/member_<m>/{nbe,npe,standardisation}.bson   trained CPU states
#   output/models/<config>/member_<m>/{nbe,npe}_checkpoints/          NeuralEstimators checkpoints and loss curves
#   output/models/<config>/member_<m>/train.toml                      provenance, timings, final losses

using NeuralNSUM, Random, Statistics, Flux, TOML, Dates, BSON
using CUDA
using NeuralEstimators: quantileloss

length(ARGS) >= 2 || error("usage: scripts/10_train.jl <config> <member>")
const CONFIG, MEMBER = ARGS[1], parse(Int, ARGS[2])
const USE_GPU = get(ENV, "USE_GPU", "1") == "1" && CUDA.functional()
USE_GPU && use_cuda!()   # Flux.gpu is a no-op without this (see use_cuda!)

ex = load_experiment(CONFIG)
cfg = ex.cfg
dir = joinpath(model_dir(ex.name), "member_$MEMBER")
mkpath(dir)
println("Experiment $(ex.name), member $MEMBER | model $(model_name(ex.model)) | n = $(ex.design.n), ",
        "clusters = $(nclusters(ex.design)) | θ dim = $(nparams(ex.prior)) | threads = $(Threads.nthreads()) | GPU = $USE_GPU")
USE_GPU && println(CUDA.name(CUDA.device()), ", CUDA runtime ", CUDA.runtime_version())

# The standardisation of the expert summaries depends only on the config, so
# every member gets the same constants.
t_pilot = @elapsed st = pilot_standardisation(ex.model, ex.design, ex.prior; n = 512, seed = cfg["nbe"]["seed"])
println("Pilot standardisation: $(round(t_pilot; digits = 1)) s")

# ---- NBE --------------------------------------------------------------------
nb = cfg["nbe"]
Random.seed!(nb["seed"] + MEMBER)
nbe = build_nbe_from_config(ex, st)
println("NBE parameters: ", sum(length, Flux.trainables(nbe)))
t_nbe = @elapsed nbe = train_quantile_estimator(nbe, ex.model, ex.design, ex.prior;
    seed = nb["seed"] + 1000 * MEMBER, K = nb["K"], K_val = nb["K_val"], epochs = nb["epochs"],
    batchsize = nb["batchsize"], stopping_epochs = nb["stopping_epochs"], prefetch = get(nb, "prefetch", 4),
    optimiser = Flux.setup(Adam(nb["learning_rate"]), nbe),
    use_gpu = USE_GPU, savepath = joinpath(dir, "nbe_checkpoints"))
nbe = cpu(nbe)
println("NBE trained in $(round(t_nbe / 60; digits = 1)) min")

# ---- NPE on the frozen NBE summary ----------------------------------------------
npe = nothing; t_npe = 0.0
np = get(cfg, "npe", Dict("enabled" => false))
if np["enabled"]
    Random.seed!(np["seed"] + MEMBER)
    npe = build_npe_from_config(ex, nbe)
    println("NPE trainable parameters: ", sum(length, Flux.trainables(npe)))
    t_npe = @elapsed npe = train_npe(npe, ex.model, ex.design, ex.prior;
        seed = np["seed"] + 1000 * MEMBER, K = np["K"], K_val = np["K_val"], epochs = np["epochs"],
        batchsize = np["batchsize"], stopping_epochs = np["stopping_epochs"], prefetch = get(np, "prefetch", 4),
        optimiser = Flux.setup(Adam(np["learning_rate"]), npe),
        use_gpu = USE_GPU, savepath = joinpath(dir, "npe_checkpoints"))
    npe = cpu(npe)
    println("NPE trained in $(round(t_npe / 60; digits = 1)) min")
end

save_member(dir, nbe, npe, st)

# quick held-out check: the quantile loss of this member on 256 fresh data sets
rng = Xoshiro(424242)
U = make_sampler(ex.prior; rng)(256)
b = make_simulator(ex.model, ex.design, ex.prior; rng)(U)
heldout = quantileloss(nbe(b), U, nbe.probs)

meta = provenance(; seed = nb["seed"] + MEMBER)
meta["experiment"] = ex.name
meta["config_path"] = relpath(ex.path, normpath(joinpath(@__DIR__, "..")))
meta["member"] = MEMBER
meta["finished"] = string(now())
meta["threads"] = Threads.nthreads()
meta["gpu"] = USE_GPU ? CUDA.name(CUDA.device()) : "none"
meta["minutes"] = Dict("pilot" => t_pilot / 60, "nbe" => t_nbe / 60, "npe" => t_npe / 60)
meta["nbe_heldout_quantile_loss"] = Float64(heldout)
# training curves written by NeuralEstimators: rows are [train val], row 1 is the initial risk
function curve_stats(path, minutes)
    f = joinpath(path, "loss_per_epoch.bson")
    isfile(f) || return Dict{String, Any}()
    L = BSON.load(f)[:loss_per_epoch]
    ep = size(L, 1) - 1
    Dict("epochs_run" => ep, "best_val_loss" => Float64(minimum(L[:, 2])),
         "final_train_loss" => Float64(L[end, 1]), "minutes_per_epoch" => ep > 0 ? minutes / ep : NaN)
end
meta["nbe_params"] = sum(length, Flux.trainables(nbe))
meta["nbe_curve"] = curve_stats(joinpath(dir, "nbe_checkpoints"), t_nbe / 60)
if !isnothing(npe)
    meta["npe_params"] = sum(length, Flux.trainables(npe))
    meta["npe_curve"] = curve_stats(joinpath(dir, "npe_checkpoints"), t_npe / 60)
end
open(io -> TOML.print(io, meta), joinpath(dir, "train.toml"), "w")
println("Saved member $MEMBER to $dir (held-out quantile loss $(round(heldout; digits = 4)))")
