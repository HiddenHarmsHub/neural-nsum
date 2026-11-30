# Train an interval-NBE on the standard Binomial-independent NSUM simulator.
#
# Companion to src/train_{sbm,latent,recall}_intnbe.jl. This is the
# well-specified baseline used in §5.1 of the paper after the merge of the
# old §5.1 (point-NBE baseline) with §5.6 (MCMC misspecification benchmark):
# the same interval-NBE architecture and training protocol used on the three
# intractable DGPs, but with data simulated from the standard NSUM model so
# that HMC on the Binomial-independent likelihood is also well-specified.
# Recovery and coverage here should match HMC under the same well-specified
# regime, and act as a positive control for the framework before we move on
# to the misspecified DGPs.
#
# Outputs (mirroring train_sbm_intnbe.jl):
#   output/models/nsum_intnbe_standard.bson           (full estimator)
#   output/models/nsum_intnbe_standard_state.bson     (params + arch)
#
# Env-var overrides:
#   NPE_SEED         default 20260605
#   NPE_TRAIN_SIZE   default 5000
#   NPE_EPOCHS       default 200
#   NPE_M            default 1
#
# Run locally:
#   julia --project=. src/train_standard_intnbe.jl
#
# Run on BlueBEAR:
#   sbatch hpc/run_standard_intnbe.slurm

include(joinpath(@__DIR__, "nsum_functions.jl"))
using Statistics, Random, BSON, Flux

const _DEFAULT_SEED = 20260605
seed = parse(Int, get(ENV, "NPE_SEED", string(_DEFAULT_SEED)))
Random.seed!(seed)
seed_tag = haskey(ENV, "NPE_SEED") ? "_seed$(seed)" : ""

# ============================================================================
# Configuration — matches the three intractable interval-NBE scripts
# ============================================================================

known_prevalences = Float32[0.02, 0.015, 0.01]
K_known   = length(known_prevalences)
K_hidden  = 3
K_total   = K_known + K_hidden
n_respondents = 500

p_prior = DEFAULT_HIDDEN_PRIORS

train_size = parse(Int, get(ENV, "NPE_TRAIN_SIZE", "5000"))
epochs     = parse(Int, get(ENV, "NPE_EPOCHS",     "200"))
m_train    = parse(Int, get(ENV, "NPE_M",          "1"))

inner_width  = 128
inner_depth  = 2
encoding_dim = 64
outer_width  = 128
outer_depth  = 2

probs = Float32[0.025, 0.5, 0.975]

println("=== Training standard-NSUM interval-NBE  (probs = $probs) ===\n")
println("Seed:           $seed")
println("n_respondents:  $n_respondents")
println("Train:          K = $train_size, epochs = $epochs, m = $m_train")
println("p_prior:        DEFAULT_HIDDEN_PRIORS\n")

# ============================================================================
# Sampler / simulator — standard Binomial-independent NSUM
# ============================================================================

base_sampler = function(n_reps)
    hcat([sample_parameters(K_hidden; p_dist = p_prior) for _ in 1:n_reps]...)
end
base_simulator = nsum_simulator_standard(n_respondents, known_prevalences)

# log-p reparameterisation, matching the three intractable interval-NBEs
p_idx     = (3:(2 + K_hidden))
sampler   = log_p_sampler(base_sampler;     p_idx = p_idx)
log_p_sim = exp_p_simulator(base_simulator; p_idx = p_idx)
ne_sim    = qnbe_simulator(log_p_sim)

# ============================================================================
# Build + train
# ============================================================================

estimator = construct_nsum_intnbe(
    K_total, K_known, K_hidden;
    probs        = probs,
    inner_width  = inner_width,
    inner_depth  = inner_depth,
    encoding_dim = encoding_dim,
    outer_width  = outer_width,
    outer_depth  = outer_depth,
)

println("Training...")
t_train = @elapsed begin
    estimator = train(estimator, sampler, ne_sim;
        K = train_size, epochs = epochs, m = m_train)
end
println("Trained in $(round(t_train / 60, digits = 1)) min.\n")

# ============================================================================
# Quick in-sample recovery + coverage check
# ============================================================================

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
println(rpad("param", 10),
        rpad("true mean", 11),
        rpad("med pred",  11),
        rpad("bias",  11),
        rpad("MAE",   11),
        rpad("corr",  8),
        rpad("cov95", 8),
        "mean PI width")
println("─" ^ 86)
for i in 1:n_params
    tv  = Float64.(vec(θ_test[i, :]))
    pv  = Float64.(post_med[i, :])
    lo  = Float64.(post_lo[i, :])
    hi  = Float64.(post_hi[i, :])
    bias = mean(pv .- tv)
    mae  = mean(abs.(pv .- tv))
    c    = cor(tv, pv)
    cov  = mean(lo .<= tv .<= hi)
    width = mean(hi .- lo)
    println(rpad(param_names[i], 10),
            rpad(round(mean(tv), digits = 4), 11),
            rpad(round(mean(pv), digits = 4), 11),
            rpad(round(bias,     digits = 4), 11),
            rpad(round(mae,      digits = 4), 11),
            rpad(round(c,        digits = 3), 8),
            rpad(round(cov,      digits = 3), 8),
            round(width, digits = 4))
end

# ============================================================================
# Persist
# ============================================================================

mkpath("output/models")
model_path = "output/models/nsum_intnbe_standard$(seed_tag).bson"
state_path = "output/models/nsum_intnbe_standard$(seed_tag)_state.bson"
BSON.@save model_path estimator
println("\nFull interval-NBE saved to: $model_path")
model_state = Flux.state(estimator)
arch = (; K_total, K_known, K_hidden,
        inner_width, inner_depth, encoding_dim,
        outer_width, outer_depth, probs)
BSON.@save state_path model_state arch
println("Parameter state + architecture saved to: $state_path")
