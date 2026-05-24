# Train an interval-NBE on recall-subset NSUM simulations.
# See src/train_sbm_intnbe.jl for the rationale (median + 95% PI).
#
# Run:
#   julia --project=. src/train_recall_intnbe.jl

include(joinpath(@__DIR__, "nsum_functions.jl"))
include(joinpath(@__DIR__, "recall_nsum.jl"))
using Statistics, Random, Flux

const _DEFAULT_SEED = 20240603
seed = parse(Int, get(ENV, "NPE_SEED", string(_DEFAULT_SEED)))
Random.seed!(seed)
seed_tag = haskey(ENV, "NPE_SEED") ? "_seed$(seed)" : ""

known_prevalences = Float32[0.02, 0.015, 0.01]
K_known   = length(known_prevalences)
K_hidden  = 3
K_total   = K_known + K_hidden
n_respondents = 500

p_prior  = DEFAULT_HIDDEN_PRIORS
m_q_dist = Uniform(0.3, 0.9)
κ_q_dist = Uniform(2.0, 50.0)

train_size = parse(Int, get(ENV, "NPE_TRAIN_SIZE", "5000"))
epochs     = parse(Int, get(ENV, "NPE_EPOCHS",     "200"))
m_train    = parse(Int, get(ENV, "NPE_M",          "1"))

inner_width  = 128
inner_depth  = 2
encoding_dim = 64
outer_width  = 128
outer_depth  = 2

probs = Float32[0.025, 0.5, 0.975]

println("=== Training recall-subset NSUM interval-NBE  (probs = $probs) ===\n")
println("Train: K = $train_size, epochs = $epochs, m = $m_train\n")

base_sampler = function(n_reps)
    hcat([sample_parameters(K_hidden; p_dist = p_prior) for _ in 1:n_reps]...)
end
base_simulator = nsum_simulator_recall(
    n_respondents, known_prevalences;
    m_q_dist = m_q_dist, κ_q_dist = κ_q_dist,
)

p_idx     = (3:(2 + K_hidden))
sampler   = log_p_sampler(base_sampler;     p_idx = p_idx)
log_p_sim = exp_p_simulator(base_simulator; p_idx = p_idx)
ne_sim    = qnbe_simulator(log_p_sim)

estimator = construct_nsum_intnbe(
    K_total, K_known, K_hidden;
    probs = probs,
    inner_width = inner_width, inner_depth = inner_depth,
    encoding_dim = encoding_dim,
    outer_width = outer_width, outer_depth = outer_depth,
)

println("Training...")
t_train = @elapsed begin
    estimator = train(estimator, sampler, ne_sim;
        K = train_size, epochs = epochs, m = m_train)
end
println("Trained in $(round(t_train / 60, digits = 1)) min.\n")

n_test = 200
θ_test = sampler(n_test)
Z_test = ne_sim(θ_test, 1)

param_names = ["μ_d", "σ_d", "log_p_1", "log_p_2", "log_p_3"]
n_params = 2 + K_hidden
T = length(probs)

post_lo  = zeros(n_params, n_test)
post_med = zeros(n_params, n_test)
post_hi  = zeros(n_params, n_test)

println("Inference for $n_test test datasets...")
t_infer = @elapsed begin
    for i in 1:n_test
        Q  = estimator(Z_test[i])
        Qr = reshape(Q, n_params, T)
        post_lo[:,  i] = Qr[:, 1]
        post_med[:, i] = Qr[:, 2]
        post_hi[:,  i] = Qr[:, 3]
    end
end
println("Done in $(round(t_infer, digits = 2))s.\n")

println("Median recovery + 95% interval coverage + mean PI width:")
println("─" ^ 86)
println(rpad("param", 8), rpad("true mean", 11), rpad("med pred", 11),
        rpad("bias", 11), rpad("MAE", 11), rpad("corr", 8),
        rpad("cov95", 8), "mean PI width")
println("─" ^ 86)
for i in 1:n_params
    tv = Float64.(vec(θ_test[i, :]))
    pv = Float64.(post_med[i, :])
    lo = Float64.(post_lo[i, :]); hi = Float64.(post_hi[i, :])
    bias = mean(pv .- tv); mae = mean(abs.(pv .- tv)); c = cor(tv, pv)
    cov  = mean(lo .<= tv .<= hi); width = mean(hi .- lo)
    println(rpad(param_names[i], 8),
            rpad(round(mean(tv), digits = 4), 11),
            rpad(round(mean(pv), digits = 4), 11),
            rpad(round(bias,     digits = 4), 11),
            rpad(round(mae,      digits = 4), 11),
            rpad(round(c,        digits = 3), 8),
            rpad(round(cov,      digits = 3), 8),
            round(width, digits = 4))
end

mkpath("output/models")
model_path = "output/models/nsum_intnbe_recall$(seed_tag).bson"
state_path = "output/models/nsum_intnbe_recall$(seed_tag)_state.bson"
BSON.@save model_path estimator
println("\nFull interval-NBE saved to: $model_path")
model_state = Flux.state(estimator)
arch = (; K_total, K_known, K_hidden,
        inner_width, inner_depth, encoding_dim,
        outer_width, outer_depth, probs)
BSON.@save state_path model_state arch
println("Parameter state + architecture saved to: $state_path")
