# Train an SBM-NSUM interval-NBE at the Rwanda configuration and apply it
# to the real Rwanda survey, recording posterior median + 95 % prediction
# interval per parameter and per implied hidden-population size.
#
# Run:  julia --project=. src/analyze_rwanda_intnbe_sbm.jl
#
# Optional env vars:
#   NPE_TRAIN_SIZE  (default 5000)   — number of simulated training datasets
#   NPE_EPOCHS      (default 100)    — training epochs
#   NPE_SEED        (default 20240701)

include(joinpath(@__DIR__, "rwanda_intnbe_common.jl"))

using Random, Flux, BSON, CSV, DataFrames, Statistics

const _DEFAULT_SEED = 20240701
seed = parse(Int, get(ENV, "NPE_SEED", string(_DEFAULT_SEED)))
Random.seed!(seed)

cfg = rwanda_config()
K_total = cfg.K_known + cfg.K_hidden

println("=== Rwanda SBM-NSUM interval-NBE ===")
println("n = $(cfg.n_respondents), K_known = $(cfg.K_known), K_hidden = $(cfg.K_hidden)")
println("Killworth anchors: μ_d ≈ $(round(cfg.μ_d_kw, digits=2)), σ_d ≈ $(round(cfg.σ_d_kw, digits=2))")
println()

train_size = parse(Int, get(ENV, "NPE_TRAIN_SIZE", "3000"))
epochs     = parse(Int, get(ENV, "NPE_EPOCHS",     "50"))

# Architecture — same widths/depths as the methods-section interval-NBEs so
# the comparison plot stays apples-to-apples.
inner_width, inner_depth, encoding_dim = 128, 2, 64
outer_width, outer_depth = 128, 2
probs = Float32[0.025, 0.5, 0.975]

# SBM nuisance prior (matches training of nsum_npe_sbm)
sampler   = rwanda_sampler(cfg.K_hidden)
simulator_3d = rwanda_simulator(:sbm, cfg;
    B = 5, ρ_dist = Uniform(1.0, 20.0), π_conc = 2.0, ω_conc = 0.5)
# qnbe_simulator wraps the (features × n × batch) array into the
# Vector{Matrix} layout expected by DeepSet during training/inference.
ne_sim = qnbe_simulator(simulator_3d)

estimator = construct_nsum_intnbe(
    K_total, cfg.K_known, cfg.K_hidden;
    probs        = probs,
    inner_width  = inner_width, inner_depth = inner_depth,
    encoding_dim = encoding_dim,
    outer_width  = outer_width, outer_depth = outer_depth,
)

println("Training ($(train_size) datasets × $(epochs) epochs)...")
t_train = @elapsed begin
    estimator = train(estimator, sampler, ne_sim;
        K = train_size, epochs = epochs, m = 1)
end
println("Trained in $(round(t_train / 60, digits = 1)) min.\n")

# Apply to real data
X_real = prepare_rwanda_intnbe_input(cfg)
println("Real-data input shape: $(size(X_real))")

T = length(probs)
Q = reshape(estimator(X_real), 2 + cfg.K_hidden, T)   # rows = params, cols = quantiles

rows = summarise_intnbe(Q, cfg; model_name = "SBM", probs = probs)
println("\nInterval-NBE summary (SBM):")
for r in rows
    println("  $(rpad(r.parameter, 22)) med=$(round(r.post_med, sigdigits=4))  " *
            "95%=[$(round(r.ci_lo, sigdigits=4)), $(round(r.ci_hi, sigdigits=4))]")
end

# Save
outdir = "output/rwanda"
mkpath(outdir)
CSV.write(joinpath(outdir, "intnbe_summary_sbm.csv"), DataFrame(rows))

mkpath("output/models")
model_state = Flux.state(estimator)
arch = (; K_total, cfg.K_known, cfg.K_hidden,
        inner_width, inner_depth, encoding_dim,
        outer_width, outer_depth, probs)
BSON.@save "output/models/rwanda_intnbe_sbm_state.bson" model_state arch
println("\nSaved: output/rwanda/intnbe_summary_sbm.csv, " *
        "output/models/rwanda_intnbe_sbm_state.bson")
