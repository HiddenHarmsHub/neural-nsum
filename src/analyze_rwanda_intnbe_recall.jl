# Train a recall-subset NSUM interval-NBE at the Rwanda configuration and
# apply it to the real Rwanda survey.
#
# Run:  julia --project=. src/analyze_rwanda_intnbe_recall.jl

include(joinpath(@__DIR__, "rwanda_intnbe_common.jl"))

using Random, Flux, BSON, CSV, DataFrames, Statistics

const _DEFAULT_SEED = 20240703
seed = parse(Int, get(ENV, "NPE_SEED", string(_DEFAULT_SEED)))
Random.seed!(seed)

cfg = rwanda_config()
K_total = cfg.K_known + cfg.K_hidden

println("=== Rwanda recall-subset NSUM interval-NBE ===")
println("n = $(cfg.n_respondents), K_known = $(cfg.K_known), K_hidden = $(cfg.K_hidden)")
println()

train_size = parse(Int, get(ENV, "NPE_TRAIN_SIZE", "3000"))
epochs     = parse(Int, get(ENV, "NPE_EPOCHS",     "50"))

inner_width, inner_depth, encoding_dim = 128, 2, 64
outer_width, outer_depth = 128, 2
probs = Float32[0.025, 0.5, 0.975]

sampler   = rwanda_sampler(cfg.K_hidden)
simulator_3d = rwanda_simulator(:recall, cfg;
    m_q_dist = Uniform(0.3, 0.9), κ_q_dist = Uniform(2.0, 50.0))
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

X_real = prepare_rwanda_intnbe_input(cfg)
T = length(probs)
Q = reshape(estimator(X_real), 2 + cfg.K_hidden, T)

rows = summarise_intnbe(Q, cfg; model_name = "Recall", probs = probs)
println("Interval-NBE summary (recall):")
for r in rows
    println("  $(rpad(r.parameter, 22)) med=$(round(r.post_med, sigdigits=4))  " *
            "95%=[$(round(r.ci_lo, sigdigits=4)), $(round(r.ci_hi, sigdigits=4))]")
end

outdir = "output/rwanda"
mkpath(outdir)
CSV.write(joinpath(outdir, "intnbe_summary_recall.csv"), DataFrame(rows))

mkpath("output/models")
model_state = Flux.state(estimator)
arch = (; K_total, cfg.K_known, cfg.K_hidden,
        inner_width, inner_depth, encoding_dim,
        outer_width, outer_depth, probs)
BSON.@save "output/models/rwanda_intnbe_recall_state.bson" model_state arch
println("\nSaved recall results to output/rwanda/ and output/models/")
