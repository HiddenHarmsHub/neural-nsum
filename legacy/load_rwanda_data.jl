# Load and prepare Rwanda NSUM data for neural estimation
#
# This script loads the Rwanda HIV key population survey data and prepares it
# for use with our neural Bayes estimators.
#
# Run from project root: julia --project=. src/load_rwanda_data.jl

using CSV
using DataFrames
using Statistics

"""
Load the Rwanda NSUM survey data.
Returns: (survey_df, knownpop_df)
"""
function load_rwanda_data()
    survey_path = joinpath(@__DIR__, "..", "data", "networkreporting_survey.csv")
    knownpop_path = joinpath(@__DIR__, "..", "data", "networkreporting_knownpop.csv")

    # Some columns have "NA" strings - handle them properly
    survey = CSV.read(survey_path, DataFrame; missingstring=["NA", ""])
    knownpop = CSV.read(knownpop_path, DataFrame)

    return survey, knownpop
end

"""
Safely convert column to Float32, handling missing values.
"""
function safe_float32(col)
    result = zeros(Float32, length(col))
    for i in eachindex(col)
        v = col[i]
        if ismissing(v)
            result[i] = 0.0f0  # Treat missing as 0
        else
            result[i] = Float32(v)
        end
    end
    return result
end

"""
Extract ARD (Aggregated Relational Data) matrix from survey.
Returns: Y_known, Y_hidden, known_prevalences, hidden_names
"""
function extract_ard_matrices(survey::DataFrame, knownpop::DataFrame;
                               total_population::Int = 10_000_000)  # Rwanda ~10M at survey time
    # Known population columns (match to knownpop table)
    # Column names use dots in CSV
    known_names = knownpop[!, Symbol("known.popn")]
    known_sizes = knownpop[!, :size]

    # Hidden population columns (using dots as in CSV)
    hidden_names = ["sex.workers", "msm", "idu", "clients"]

    # Extract Y matrices
    survey_cols = string.(names(survey))

    # Build known population matrix
    n = nrow(survey)
    K_known = length(known_names)
    Y_known = zeros(Float32, n, K_known)

    for (k, name) in enumerate(known_names)
        if name in survey_cols
            Y_known[:, k] = safe_float32(survey[!, Symbol(name)])
        else
            @warn "Column $name not found in survey"
        end
    end

    # Build hidden population matrix
    K_hidden = length(hidden_names)
    Y_hidden = zeros(Float32, n, K_hidden)

    for (k, name) in enumerate(hidden_names)
        if name in survey_cols
            Y_hidden[:, k] = safe_float32(survey[!, Symbol(name)])
        else
            @warn "Column $name not found in survey"
        end
    end

    # Compute known prevalences
    known_prevalences = Float32.(known_sizes ./ total_population)

    return Y_known, Y_hidden, known_prevalences, known_names, hidden_names
end

"""
Estimate network degrees using known populations (basic NSUM estimator).
d̂_i = Σ_k y_ik / Σ_k p_k
"""
function estimate_degrees(Y_known::Matrix, known_prevalences::Vector)
    total_counts = sum(Y_known, dims=2)
    total_prevalence = sum(known_prevalences)
    degrees = vec(total_counts) ./ total_prevalence
    return max.(degrees, 1.0)  # Ensure positive
end

"""
Estimate hidden population prevalences (basic NSUM estimator).
p̂_k = Σ_i y_ik / Σ_i d̂_i
"""
function estimate_prevalences(Y_hidden::Matrix, degrees::Vector)
    total_degree = sum(degrees)
    prevalences = vec(sum(Y_hidden, dims=1)) ./ total_degree
    return prevalences
end

"""
Convert count data to bins for neural estimator.
Bins: 0, 1-5, 6-10, 11-20, 21+
"""
function counts_to_bins(counts::AbstractArray)
    bins = similar(counts, Float32)
    for i in eachindex(counts)
        c = counts[i]
        if c == 0
            bins[i] = 1.0f0
        elseif c <= 5
            bins[i] = 2.0f0
        elseif c <= 10
            bins[i] = 3.0f0
        elseif c <= 20
            bins[i] = 4.0f0
        else
            bins[i] = 5.0f0
        end
    end
    return bins
end

"""
Prepare data in mixed format for neural estimator.
Known populations: log(count + 1)
Hidden populations: bin indices (1-5)
"""
function prepare_for_neural_estimator(Y_known::Matrix, Y_hidden::Matrix,
                                       known_prevalences::Vector)
    n = size(Y_known, 1)
    K_known = size(Y_known, 2)
    K_hidden = size(Y_hidden, 2)

    # Transform known populations: log(count + 1)
    Y_known_transformed = log1p.(Y_known)

    # Transform hidden populations: bin indices
    Y_hidden_binned = counts_to_bins(Y_hidden)

    # Combine into mixed format matrix
    # Format: [Y_known_transformed | Y_hidden_binned]
    Y_mixed = hcat(Y_known_transformed, Y_hidden_binned)

    # Reshape for neural estimator: (features × n × 1)
    # Features = K_known + K_hidden + K_known (data + known prevalences appended)
    K_total = K_known + K_hidden

    # Create input tensor with known prevalences appended to each row
    prev_row = reshape(known_prevalences, 1, K_known)
    prev_matrix = repeat(prev_row, n, 1)

    # Full input: [data columns | known prevalences]
    full_input = hcat(Y_mixed, prev_matrix)

    # Reshape to (features × n × 1) for batch of 1
    X = reshape(permutedims(full_input), (K_total + K_known, n, 1))

    return Float32.(X)
end

# Main analysis
function main()
    println("=" ^ 70)
    println("Loading Rwanda NSUM Data")
    println("=" ^ 70)
    println()

    # Load data
    survey, knownpop = load_rwanda_data()
    println("Loaded survey: $(nrow(survey)) respondents, $(ncol(survey)) variables")
    println("Loaded known populations: $(nrow(knownpop)) populations")
    println()

    # Extract ARD matrices
    total_population = 10_000_000  # Rwanda population ~10M at survey time
    Y_known, Y_hidden, known_prevalences, known_names, hidden_names =
        extract_ard_matrices(survey, knownpop; total_population=total_population)

    println("Known populations: $(length(known_names))")
    println("Hidden populations: $(length(hidden_names)) - $(hidden_names)")
    println()

    # Summary statistics
    println("=" ^ 70)
    println("Response Summary")
    println("=" ^ 70)
    println()

    println("Known population responses (top 10 by mean):")
    known_means = vec(mean(Y_known, dims=1))
    sorted_idx = sortperm(known_means, rev=true)[1:10]
    for i in sorted_idx
        println("  $(known_names[i]): mean=$(round(known_means[i], digits=2)), " *
                "max=$(Int(maximum(Y_known[:, i]))), prevalence=$(round(known_prevalences[i]*100, digits=3))%")
    end
    println()

    println("Hidden population responses:")
    hidden_means = vec(mean(Y_hidden, dims=1))
    for (i, name) in enumerate(hidden_names)
        nonzero_pct = 100 * sum(Y_hidden[:, i] .> 0) / size(Y_hidden, 1)
        println("  $name: mean=$(round(hidden_means[i], digits=2)), " *
                "max=$(Int(maximum(Y_hidden[:, i]))), nonzero=$(round(nonzero_pct, digits=1))%")
    end
    println()

    # Basic NSUM estimates
    println("=" ^ 70)
    println("Basic NSUM Estimates (Killworth method)")
    println("=" ^ 70)
    println()

    degrees = estimate_degrees(Y_known, known_prevalences)
    println("Estimated degrees:")
    println("  Mean: $(round(mean(degrees), digits=1))")
    println("  Median: $(round(median(degrees), digits=1))")
    println("  Std: $(round(std(degrees), digits=1))")
    println("  Range: $(round(minimum(degrees), digits=1)) - $(round(maximum(degrees), digits=1))")
    println()

    # Log-normal fit
    log_degrees = log.(degrees)
    μ_d = mean(log_degrees)
    σ_d = std(log_degrees)
    println("Log-normal fit:")
    println("  μ_d = $(round(μ_d, digits=3))")
    println("  σ_d = $(round(σ_d, digits=3))")
    println()

    prevalences = estimate_prevalences(Y_hidden, degrees)
    println("Hidden population prevalence estimates:")
    for (i, name) in enumerate(hidden_names)
        size_estimate = round(Int, prevalences[i] * total_population)
        println("  $name: $(round(prevalences[i] * 100, digits=4))% " *
                "(≈ $(size_estimate) people)")
    end
    println()

    # Prepare data for neural estimator
    println("=" ^ 70)
    println("Preparing Data for Neural Estimator")
    println("=" ^ 70)
    println()

    X = prepare_for_neural_estimator(Y_known, Y_hidden, known_prevalences)
    println("Input tensor shape: $(size(X))")
    println("  Features: $(size(X, 1)) = $(size(Y_known, 2)) known + $(size(Y_hidden, 2)) hidden + $(size(Y_known, 2)) prevalences")
    println("  Respondents: $(size(X, 2))")
    println("  Batches: $(size(X, 3))")

    return survey, knownpop, Y_known, Y_hidden, known_prevalences, hidden_names, X
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
