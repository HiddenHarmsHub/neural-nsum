# Out-of-distribution evaluation for the trained interval-NBEs.
#
# For each generative model (SBM, latent-space, recall-subset) we simulate
# prior-predictive datasets under three priors:
#
#   1. baseline  : DEFAULT_HIDDEN_PRIORS  (= the prior the NBE was trained on)
#                  Beta(2,200), Beta(2,600), Beta(1,1000)
#   2. wider     : same means, doubled variance — halve each Beta's (α, β)
#                  Beta(1,100), Beta(1,300), Beta(0.5,500)
#   3. broad     : means roughly preserved but heavier right tail
#                  Beta(1,75),  Beta(1,200), Beta(0.5,300)
#
# All three priors are inside the broad biological range we expect for hidden
# populations, but priors 2 and 3 push more mass into the right tail than the
# NBE saw during training. Degraded calibration here demonstrates that the
# 95% PI coverage is conditional on the prior.
#
# For each (model, prior) pair we report per-parameter:
#   - true mean, median bias, MAE on the natural / log scale used by the
#     network, mean PI width, empirical 95% PI coverage.
#
# Outputs (under output/intnbe_ood/):
#   raw_<model>_<setting>.csv        — per-draw predictions (N rows × 5 params)
#   summary_<model>_<setting>.csv    — per-param diagnostics
#   coverage_table.csv               — long-format aggregate
#   coverage_table.tex               — booktabs LaTeX, paste-ready
#
# Run:
#   julia --project=. src/eval_intnbe_ood.jl
#
# Optional env vars:
#   OOD_N      (default 1000)        — number of (θ*, Y*) draws per (model, setting)
#   OOD_SEED   (default 20260428)    — base RNG seed

include(joinpath(@__DIR__, "nsum_functions.jl"))
include(joinpath(@__DIR__, "sbm_nsum.jl"))
include(joinpath(@__DIR__, "latent_nsum.jl"))
include(joinpath(@__DIR__, "recall_nsum.jl"))

using Statistics, Random, BSON, CSV, DataFrames, Flux, Distributions, Printf

const KNOWN_PREVALENCES = Float32[0.02, 0.015, 0.01]
const K_KNOWN           = length(KNOWN_PREVALENCES)
const K_HIDDEN          = 3
const K_TOTAL           = K_KNOWN + K_HIDDEN
const N_RESPONDENTS     = 500
const N_PARAMS          = 2 + K_HIDDEN
const PARAM_NAMES       = ["μ_d", "σ_d", "log_p_1", "log_p_2", "log_p_3"]
const PARAM_LATEX       = ["\$\\mu_d\$", "\$\\sigma_d\$",
                           "\$\\log p_1\$", "\$\\log p_2\$", "\$\\log p_3\$"]

const N_EVAL  = parse(Int, get(ENV, "OOD_N",    "1000"))
const SEED0   = parse(Int, get(ENV, "OOD_SEED", "20260428"))

const MODELS  = ["sbm", "latent", "recall"]

# Three priors, ordered most-conservative → broadest. The "baseline" must
# agree with DEFAULT_HIDDEN_PRIORS — we list it explicitly here as a guard.
const PRIOR_SETTINGS = [
    (
        key   = "baseline",
        label = "Training prior",
        prior = [Beta(2.0, 200.0), Beta(2.0, 600.0), Beta(1.0, 1000.0)],
    ),
    (
        key   = "wider",
        label = "Wider (variance \$\\times 2\$)",
        prior = [Beta(1.0, 100.0), Beta(1.0, 300.0), Beta(0.5, 500.0)],
    ),
    (
        key   = "broad",
        label = "Broad (heavier tail)",
        prior = [Beta(1.0, 75.0),  Beta(1.0, 200.0), Beta(0.5, 300.0)],
    ),
]

const MODEL_LABEL = Dict(
    "sbm"    => "Stochastic block model",
    "latent" => "Latent-space",
    "recall" => "Recall-subset",
)

const STATE_PATH = Dict(
    "sbm"    => "output/models/nsum_intnbe_sbm_state.bson",
    "latent" => "output/models/nsum_intnbe_latent_state.bson",
    "recall" => "output/models/nsum_intnbe_recall_state.bson",
)

# ============================================================================
# Per-model simulator and NBE constructor
# ============================================================================

function build_simulator(model::String)
    if model == "sbm"
        return nsum_simulator_sbm(N_RESPONDENTS, KNOWN_PREVALENCES;
            B = 5, ρ_dist = Uniform(1.0, 20.0), π_conc = 2.0, ω_conc = 0.5)
    elseif model == "latent"
        return nsum_simulator_latent(N_RESPONDENTS, KNOWN_PREVALENCES;
            τ_dist = Uniform(0.3, 2.0), σ_μ_dist = Uniform(0.5, 2.0))
    else
        return nsum_simulator_recall(N_RESPONDENTS, KNOWN_PREVALENCES;
            m_q_dist = Uniform(0.3, 0.9), κ_q_dist = Uniform(2.0, 50.0))
    end
end

function load_estimator(model::String)
    state_path = STATE_PATH[model]
    isfile(state_path) || error("Missing interval-NBE state: $state_path")
    BSON.@load state_path model_state arch
    estimator = construct_nsum_intnbe(
        arch.K_total, arch.K_known, arch.K_hidden;
        probs        = arch.probs,
        inner_width  = arch.inner_width,  inner_depth  = arch.inner_depth,
        encoding_dim = arch.encoding_dim,
        outer_width  = arch.outer_width,  outer_depth  = arch.outer_depth,
    )
    Flux.loadmodel!(estimator, model_state)
    return estimator, arch.probs
end

# ============================================================================
# Inner loop: simulate N draws under (model, prior), run the NBE, return a
# DataFrame of per-draw predictions and a per-param summary.
# ============================================================================

function run_one(model::String, prior::Vector{<:Distribution}, estimator, probs;
                 n::Int = N_EVAL, seed::Int = SEED0)
    Random.seed!(seed)
    base_simulator = build_simulator(model)
    base_sampler   = function(n_reps)
        hcat([sample_parameters(K_HIDDEN; p_dist = prior) for _ in 1:n_reps]...)
    end
    p_idx     = 3:(2 + K_HIDDEN)
    sampler   = log_p_sampler(base_sampler;     p_idx = p_idx)
    log_p_sim = exp_p_simulator(base_simulator; p_idx = p_idx)
    ne_sim    = qnbe_simulator(log_p_sim)

    θ_test = sampler(n)            # log-prev for prevalence rows
    Z_test = ne_sim(θ_test, 1)

    T = length(probs)
    post_lo  = zeros(N_PARAMS, n)
    post_med = zeros(N_PARAMS, n)
    post_hi  = zeros(N_PARAMS, n)
    for i in 1:n
        Q  = estimator(Z_test[i])
        Qr = reshape(Q, N_PARAMS, T)
        post_lo[:, i]  = Qr[:, 1]
        post_med[:, i] = Qr[:, (T + 1) ÷ 2]
        post_hi[:, i]  = Qr[:, T]
    end

    raw = DataFrame()
    for i in 1:N_PARAMS
        raw[!, Symbol(PARAM_NAMES[i] * "_true")]  = θ_test[i, :]
        raw[!, Symbol(PARAM_NAMES[i] * "_lower")] = post_lo[i, :]
        raw[!, Symbol(PARAM_NAMES[i] * "_med")]   = post_med[i, :]
        raw[!, Symbol(PARAM_NAMES[i] * "_upper")] = post_hi[i, :]
    end

    summary = DataFrame(param      = PARAM_NAMES,
                        true_mean  = zeros(N_PARAMS),
                        med_pred   = zeros(N_PARAMS),
                        bias       = zeros(N_PARAMS),
                        mae        = zeros(N_PARAMS),
                        cov95      = zeros(N_PARAMS),
                        mean_width = zeros(N_PARAMS))
    for i in 1:N_PARAMS
        tv = Float64.(vec(θ_test[i, :]))
        pv = Float64.(post_med[i, :])
        lo = Float64.(post_lo[i, :]); hi = Float64.(post_hi[i, :])
        summary.true_mean[i]  = mean(tv)
        summary.med_pred[i]   = mean(pv)
        summary.bias[i]       = mean(pv .- tv)
        summary.mae[i]        = mean(abs.(pv .- tv))
        summary.cov95[i]      = mean(lo .<= tv .<= hi)
        summary.mean_width[i] = mean(hi .- lo)
    end
    return raw, summary
end

# ============================================================================
# Driver: 3 models × 3 priors
# ============================================================================

mkpath("output/intnbe_ood")

agg_rows = NamedTuple[]
for model in MODELS
    estimator, probs = load_estimator(model)
    println("\n=== Model: $model  (probs = $(probs)) ===")

    for (k, ps) in enumerate(PRIOR_SETTINGS)
        seed = SEED0 + 100*findfirst(==(model), MODELS) + k
        t = @elapsed begin
            raw, summary = run_one(model, ps.prior, estimator, probs;
                                   n = N_EVAL, seed = seed)
        end
        raw_path = "output/intnbe_ood/raw_$(model)_$(ps.key).csv"
        sum_path = "output/intnbe_ood/summary_$(model)_$(ps.key).csv"
        CSV.write(raw_path, raw)
        CSV.write(sum_path, summary)

        println("  $(rpad(ps.key, 9)) — $(round(t; digits=1))s   " *
                "cov95 = ($(join([@sprintf("%.3f", c) for c in summary.cov95], ", ")))")

        for i in 1:N_PARAMS
            push!(agg_rows, (
                model      = model,
                setting    = ps.key,
                param      = PARAM_NAMES[i],
                true_mean  = summary.true_mean[i],
                bias       = summary.bias[i],
                mae        = summary.mae[i],
                cov95      = summary.cov95[i],
                mean_width = summary.mean_width[i],
            ))
        end
    end
end

agg_df = DataFrame(agg_rows)
CSV.write("output/intnbe_ood/coverage_table.csv", agg_df)
println("\nWrote output/intnbe_ood/coverage_table.csv  ($(nrow(agg_df)) rows)")

# ============================================================================
# LaTeX table — one block per generative model. Columns are grouped by prior
# (training / wider / broad), each block giving MAE | cov95 | width.
# ============================================================================

fmt(x; d::Int = 3) = @sprintf("%.*f", d, x)

open("output/intnbe_ood/coverage_table.tex", "w") do io
    println(io, raw"""
\begin{table}[!t]
  \centering
  \caption{Out-of-distribution evaluation of the interval-NBE. For each
  generative model we draw $N = """ * string(N_EVAL) * raw"""$
  prior-predictive parameter / data pairs under three priors on the hidden
  prevalences. The training prior is
  $\big(\mathrm{Beta}(2,200),\ \mathrm{Beta}(2,600),\ \mathrm{Beta}(1,1000)\big)$;
  the wider prior halves the Beta shape parameters so that the means are
  preserved but the variances roughly double; the broad prior shifts the
  Beta scales to push more mass into the right tail. For each parameter
  we report the median absolute error of the median prediction, the
  empirical coverage of the 95\,\% prediction interval, and the mean
  PI width on the network's working scale (natural for $\mu_d, \sigma_d$;
  log scale for the prevalences). Coverage that drops below the nominal
  95\,\% on the wider/broad priors quantifies how the headline
  calibration depends on the training prior.}
  \label{tab:intnbe_ood}
  \begin{tabular}{llccc cccccc}
    \toprule
    & & \multicolumn{3}{c}{Training prior} & \multicolumn{3}{c}{""" *
        PRIOR_SETTINGS[2].label *
        raw"""} & \multicolumn{3}{c}{""" *
        PRIOR_SETTINGS[3].label *
        raw"""} \\
    \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
    Generative model & Parameter & MAE & cov$_{95}$ & width & MAE & cov$_{95}$ & width & MAE & cov$_{95}$ & width \\
    \midrule""")

    for (mi, model) in enumerate(MODELS)
        for (pi_, pname) in enumerate(PARAM_NAMES)
            cells = String[]
            for ps in PRIOR_SETTINGS
                row = filter(r -> r.model == model && r.setting == ps.key && r.param == pname, eachrow(agg_df))
                isempty(row) && error("missing row for ($model, $(ps.key), $pname)")
                r = first(row)
                push!(cells, fmt(r.mae))
                push!(cells, fmt(r.cov95))
                push!(cells, fmt(r.mean_width))
            end
            left = pi_ == 1 ? MODEL_LABEL[model] : ""
            println(io, "    $left & $(PARAM_LATEX[pi_]) & ",
                    join(cells, " & "), raw" \\")
        end
        mi < length(MODELS) && println(io, raw"    \midrule")
    end

    println(io, raw"""    \bottomrule
  \end{tabular}
\end{table}""")
end
println("Wrote output/intnbe_ood/coverage_table.tex")

# ============================================================================
# Console summary table — quick look without opening LaTeX
# ============================================================================

println("\n", "─"^88)
println(rpad("model", 9), rpad("setting", 11), rpad("param", 10),
        rpad("MAE", 10), rpad("cov95", 10), rpad("width", 10), "true mean")
println("─"^88)
for r in eachrow(agg_df)
    println(rpad(r.model, 9), rpad(r.setting, 11), rpad(r.param, 10),
            rpad(round(r.mae,        digits = 4), 10),
            rpad(round(r.cov95,      digits = 3), 10),
            rpad(round(r.mean_width, digits = 4), 10),
            round(r.true_mean, digits = 4))
end
