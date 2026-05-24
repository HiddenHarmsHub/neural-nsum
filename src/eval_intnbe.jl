# Evaluate a trained interval-NBE on a fresh prior-predictive test set.
#
# This separates two questions that the paper wants to answer independently:
#   1. Is the median a good point estimate?  → MAE, bias, correlation
#   2. Is the 95% prediction interval well-calibrated?  → empirical coverage
# A useful headline can be "median is excellent, intervals are over-confident"
# or vice versa — that contrast is what this script makes visible.
#
# Run (after the matching train_<model>_intnbe.jl):
#   MODEL=sbm    julia --project=. src/eval_intnbe.jl
#   MODEL=latent julia --project=. src/eval_intnbe.jl
#   MODEL=recall julia --project=. src/eval_intnbe.jl
#
# Optional env vars:
#   EVAL_N    (default 1000)        — number of (θ*, Y*) draws
#   EVAL_TAG  (default "")          — appended to output file names
#   EVAL_SEED (default 20240801)    — RNG seed for the test set

include(joinpath(@__DIR__, "nsum_functions.jl"))
using Statistics, Random, BSON, CSV, DataFrames, Flux
using CairoMakie

model = get(ENV, "MODEL", "sbm")
model in ("sbm", "latent", "recall", "standard") ||
    error("MODEL must be one of: sbm, latent, recall, standard (got $model)")

if model == "sbm"
    include(joinpath(@__DIR__, "sbm_nsum.jl"))
elseif model == "latent"
    include(joinpath(@__DIR__, "latent_nsum.jl"))
elseif model == "recall"
    include(joinpath(@__DIR__, "recall_nsum.jl"))
end
# "standard" uses the base simulator in nsum_functions.jl — no extra include.

Random.seed!(parse(Int, get(ENV, "EVAL_SEED", "20240801")))

# ============================================================================
# Configuration
# ============================================================================

known_prevalences = Float32[0.02, 0.015, 0.01]
K_known   = length(known_prevalences)
K_hidden  = 3
K_total   = K_known + K_hidden
n_respondents = 500

p_prior = DEFAULT_HIDDEN_PRIORS
n_eval  = parse(Int, get(ENV, "EVAL_N",   "1000"))
tag     = get(ENV, "EVAL_TAG", "")

param_names = ["μ_d", "σ_d", "log_p_1", "log_p_2", "log_p_3"]
n_params    = 2 + K_hidden

# ============================================================================
# Build sampler / simulator (must match training)
# ============================================================================

if model == "sbm"
    base_simulator = nsum_simulator_sbm(
        n_respondents, known_prevalences;
        B = 5, ρ_dist = Uniform(1.0, 20.0), π_conc = 2.0, ω_conc = 0.5,
    )
    title_label = "SBM"
elseif model == "latent"
    base_simulator = nsum_simulator_latent(
        n_respondents, known_prevalences;
        τ_dist = Uniform(0.3, 2.0), σ_μ_dist = Uniform(0.5, 2.0),
    )
    title_label = "latent-space"
elseif model == "recall"
    base_simulator = nsum_simulator_recall(
        n_respondents, known_prevalences;
        m_q_dist = Uniform(0.3, 0.9), κ_q_dist = Uniform(2.0, 50.0),
    )
    title_label = "recall-subset"
else   # "standard"
    base_simulator = nsum_simulator_standard(n_respondents, known_prevalences)
    title_label = "standard"
end

base_sampler = function(n_reps)
    hcat([sample_parameters(K_hidden; p_dist = p_prior) for _ in 1:n_reps]...)
end

p_idx     = (3:(2 + K_hidden))
sampler   = log_p_sampler(base_sampler;     p_idx = p_idx)
log_p_sim = exp_p_simulator(base_simulator; p_idx = p_idx)
ne_sim    = qnbe_simulator(log_p_sim)

# ============================================================================
# Load the trained interval-NBE
# ============================================================================

state_path = "output/models/nsum_intnbe_$(model)_state.bson"
model_path = "output/models/nsum_intnbe_$(model).bson"

if isfile(state_path)
    BSON.@load state_path model_state arch
    estimator = construct_nsum_intnbe(
        arch.K_total, arch.K_known, arch.K_hidden;
        probs = arch.probs,
        inner_width = arch.inner_width,
        inner_depth = arch.inner_depth,
        encoding_dim = arch.encoding_dim,
        outer_width = arch.outer_width,
        outer_depth = arch.outer_depth,
    )
    Flux.loadmodel!(estimator, model_state)
    probs = arch.probs
    println("Loaded interval-NBE state from $state_path")
elseif isfile(model_path)
    BSON.@load model_path estimator
    probs = estimator.probs
    println("Loaded interval-NBE (full object) from $model_path")
else
    error("No interval-NBE artefact for model=$model. Re-run src/train_$(model)_intnbe.jl.")
end

T = length(probs)
println("Probability levels: $probs  (T = $T)")

# ============================================================================
# Inference loop
# ============================================================================

println("\n=== Evaluating: $n_eval prior-predictive draws ===")
θ_test = sampler(n_eval)
Z_test = ne_sim(θ_test, 1)

post_lo  = zeros(n_params, n_eval)
post_med = zeros(n_params, n_eval)
post_hi  = zeros(n_params, n_eval)

t = @elapsed begin
    for i in 1:n_eval
        Q  = estimator(Z_test[i])             # (n_params * T × 1)
        Qr = reshape(Q, n_params, T)          # (n_params × T): rows=params, cols=quantiles
        post_lo[:,  i] = Qr[:, 1]
        post_med[:, i] = Qr[:, 2]
        post_hi[:,  i] = Qr[:, 3]
    end
end
println("Inference took $(round(t, digits = 2))s.")

# ============================================================================
# Metrics
# ============================================================================

results = DataFrame(
    param = param_names,
    true_mean = zeros(n_params),
    med_pred  = zeros(n_params),
    bias      = zeros(n_params),
    mae       = zeros(n_params),
    rmse      = zeros(n_params),
    corr      = zeros(n_params),
    cov95     = zeros(n_params),
    mean_width = zeros(n_params),
)

for i in 1:n_params
    tv = Float64.(vec(θ_test[i, :]))
    pv = Float64.(post_med[i, :])
    lo = Float64.(post_lo[i, :])
    hi = Float64.(post_hi[i, :])

    results.true_mean[i]  = mean(tv)
    results.med_pred[i]   = mean(pv)
    results.bias[i]       = mean(pv .- tv)
    results.mae[i]        = mean(abs.(pv .- tv))
    results.rmse[i]       = sqrt(mean((pv .- tv) .^ 2))
    results.corr[i]       = cor(tv, pv)
    results.cov95[i]      = mean(lo .<= tv .<= hi)
    results.mean_width[i] = mean(hi .- lo)
end

println("\nPer-parameter diagnostics:")
println("─" ^ 100)
println(rpad("param", 9),
        rpad("true mean", 11),
        rpad("med pred",  11),
        rpad("bias",  10),
        rpad("MAE",   10),
        rpad("RMSE",  10),
        rpad("corr",  8),
        rpad("cov95", 8),
        "mean width")
println("─" ^ 100)
for i in 1:n_params
    println(rpad(results.param[i], 9),
            rpad(round(results.true_mean[i],  digits = 4), 11),
            rpad(round(results.med_pred[i],   digits = 4), 11),
            rpad(round(results.bias[i],       digits = 4), 10),
            rpad(round(results.mae[i],        digits = 4), 10),
            rpad(round(results.rmse[i],       digits = 4), 10),
            rpad(round(results.corr[i],       digits = 3), 8),
            rpad(round(results.cov95[i],      digits = 3), 8),
            round(results.mean_width[i], digits = 4))
end

# Headline interpretation
println("\nInterpretation guide:")
println("  cov95 ≈ 0.95  → intervals well-calibrated")
println("  cov95 <  0.95 → intervals too narrow (over-confident)")
println("  cov95 >  0.95 → intervals too wide  (under-confident)")

# ============================================================================
# Save tables
# ============================================================================

mkpath("output/intnbe")
table_path = "output/intnbe/intnbe_summary_$(model)$(tag).csv"
CSV.write(table_path, results)
println("\nSummary table → $table_path")

# Also dump the full per-draw predictions, useful for downstream plots
preds = DataFrame()
for i in 1:n_params
    preds[!, Symbol(param_names[i] * "_true")]  = θ_test[i, :]
    preds[!, Symbol(param_names[i] * "_lower")] = post_lo[i, :]
    preds[!, Symbol(param_names[i] * "_med")]   = post_med[i, :]
    preds[!, Symbol(param_names[i] * "_upper")] = post_hi[i, :]
end
preds_path = "output/intnbe/intnbe_predictions_$(model)$(tag).csv"
CSV.write(preds_path, preds)
println("Per-draw predictions → $preds_path")

# ============================================================================
# Scatter plot: true vs median, error bars = 95% PI, y=x reference line.
# Points covered by their 95% PI in seagreen, miscoverages in firebrick.
# ============================================================================

mkpath("output/plots")

fig = Figure(size = (1300, 900))
# Top-level title intentionally omitted: the LaTeX \caption in the paper
# carries the figure description, and the per-panel titles already carry
# the parameter / coverage / MAE per axis. The old global Label tended to
# overflow the figure width for the longer model names.

for (i, name) in enumerate(param_names)
    row = (i - 1) ÷ 3 + 1
    col = (i - 1) % 3 + 1
    tv = Float64.(vec(θ_test[i, :]))
    pv = Float64.(post_med[i, :])
    lo = Float64.(post_lo[i, :])
    hi = Float64.(post_hi[i, :])
    covered = (lo .<= tv) .& (tv .<= hi)

    lo_lim = min(minimum(tv), minimum(lo))
    hi_lim = max(maximum(tv), maximum(hi))
    pad    = 0.05 * (hi_lim - lo_lim + 1e-9)

    ax = Axis(fig[row, col];
        xlabel = "true $name",
        ylabel = "predicted $name",
        title  = "$name  |  cov95 = $(round(results.cov95[i], digits = 3))  " *
                 "MAE = $(round(results.mae[i], digits = 3))",
    )
    lines!(ax, [lo_lim - pad, hi_lim + pad], [lo_lim - pad, hi_lim + pad];
        color = :grey, linestyle = :dash)

    # Error bars for covered draws (seagreen) and miscovered draws (firebrick)
    for (mask, col_) in ((covered, :seagreen), (.!covered, :firebrick))
        any(mask) || continue
        rangebars!(ax, tv[mask], lo[mask], hi[mask];
            color = (col_, 0.25), linewidth = 1)
        scatter!(ax, tv[mask], pv[mask];
            color = col_, markersize = 5, strokewidth = 0)
    end

    xlims!(ax, lo_lim - pad, hi_lim + pad)
    ylims!(ax, lo_lim - pad, hi_lim + pad)
end

for c in 1:3
    colsize!(fig.layout, c, Relative(1 / 3))
end

plot_path = "output/plots/intnbe_scatter_$(model)$(tag).png"
save(plot_path, fig; px_per_unit = 2)
println("Scatter plot → $plot_path")
