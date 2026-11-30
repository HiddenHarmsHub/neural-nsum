# Basic NSUM (Killworth-style) population-size estimates for the Rwanda
# survey, computed via Dennis Feehan's networkreporting package. Mirrors
# the workflow in
# https://dennisfeehan.org/networkreporting/articles/network_scaleup.html
# but applied to all four hidden populations (sex.workers, msm, idu,
# clients) so the numbers can serve as the "Published / basic NSUM"
# benchmark column in the interval-NBE comparison table.
#
# Outputs:
#   output/rwanda/basic_nsum_estimates.csv
#     columns: population, point, ci_lo, ci_hi, n_boot
#
# Run:
#   Rscript src/rwanda_basic_nsum.R

suppressPackageStartupMessages({
  library(networkreporting)
  library(surveybootstrap)
  library(plyr)
})

set.seed(20260501)

# ---------------------------------------------------------------------------
# Load Rwanda data exactly as the package vignette does (the data are bundled
# with the package as `example.survey` and `example.knownpop.dat`).
# ---------------------------------------------------------------------------

data(example.survey, package = "networkreporting")
data(example.knownpop.dat, package = "networkreporting")

cat("survey rows: ",  nrow(example.survey),       "\n")
cat("known pops:  ",  nrow(example.knownpop.dat), "\n")

# Total Rwanda population — the vignette uses 10M; our Julia analysis uses
# 11M. Stick with 10M so the numbers match the documented vignette values
# exactly. (Switching scales the estimates by 1.10 — easy to redo if the
# paper prefers 11M.)
TOT_POPN <- 10e6

# Top-code known-population responses at 30 (per the vignette).
kp_names      <- as.character(example.knownpop.dat$known.popn)
example.survey <- topcode.data(example.survey, vars = kp_names, max = 30)

# Known-population vector (size of each anchor in Rwanda).
kp.vec <- df.to.kpvec(example.knownpop.dat,
                      kp.var   = "known.popn",
                      kp.value = "size")

# ---------------------------------------------------------------------------
# Step 1 — degree estimation (Killworth scale-up).
# ---------------------------------------------------------------------------

d.hat <- kp.individual.estimator_(resp.data        = example.survey,
                                  known.populations = kp_names,
                                  total.kp.size    = sum(kp.vec),
                                  alter.popn.size  = TOT_POPN)$dbar.Fcell.F

example.survey$d.hat <- d.hat

cat(sprintf("d.hat: median = %.2f, mean = %.2f, max = %.0f\n",
            median(d.hat, na.rm = TRUE),
            mean(d.hat,   na.rm = TRUE),
            max(d.hat,    na.rm = TRUE)))

# ---------------------------------------------------------------------------
# Step 2 — point estimate per hidden population.
# ---------------------------------------------------------------------------

hidden <- c("sex.workers", "msm", "idu", "clients")

point_estimates <- sapply(hidden, function(target) {
  est <- nsum.estimator(survey.data    = example.survey,
                        d.hat.vals     = d.hat,
                        total.popn.size = TOT_POPN,
                        y.vals         = target,
                        missing        = "complete.obs")
  est$estimate
})
cat("Point estimates:\n")
print(point_estimates)

# ---------------------------------------------------------------------------
# Step 3 — rescaled bootstrap CIs (vignette uses 100 reps; we go to 1000
# for tighter quantiles).
# ---------------------------------------------------------------------------

NBOOT <- 1000

ci_per <- function(target) {
  # bootstrap.estimates evals its arguments in a non-standard scope, so a
  # closure variable like `target` isn't visible. Build the call with the
  # literal string substituted in.
  call_args <- list(
    survey.design   = quote(~ cluster + strata(region)),
    num.reps        = NBOOT,
    estimator.fn    = "nsum.estimator",
    weights         = "indweight",
    bootstrap.fn    = "rescaled.bootstrap.sample",
    survey.data     = quote(example.survey),
    d.hat.vals      = quote(d.hat),
    total.popn.size = TOT_POPN,
    y.vals          = target,
    missing         = "complete.obs",
    verbose         = FALSE
  )
  boot <- do.call(bootstrap.estimates, call_args)
  ests <- ldply(boot, function(x) data.frame(estimate = x$estimate))$estimate
  q    <- quantile(ests, probs = c(0.025, 0.975), na.rm = TRUE)
  c(ci_lo  = unname(q[1]),
    ci_hi  = unname(q[2]),
    n_boot = sum(!is.na(ests)))
}

cat(sprintf("Running bootstrap (%d reps × %d populations)...\n",
            NBOOT, length(hidden)))
boot_results <- t(sapply(hidden, ci_per))

# ---------------------------------------------------------------------------
# Assemble + save
# ---------------------------------------------------------------------------

out <- data.frame(
  population = hidden,
  point      = round(point_estimates,            1),
  ci_lo      = round(boot_results[, "ci_lo"],    1),
  ci_hi      = round(boot_results[, "ci_hi"],    1),
  n_boot     = boot_results[, "n_boot"],
  total_popn = TOT_POPN,
  row.names  = NULL
)

cat("\nBasic NSUM estimates (Rwanda, total population = ",
    format(TOT_POPN, big.mark = ","), "):\n", sep = "")
print(out)

dir.create("output/rwanda", recursive = TRUE, showWarnings = FALSE)
write.csv(out, "output/rwanda/basic_nsum_estimates.csv", row.names = FALSE)
cat("\nSaved → output/rwanda/basic_nsum_estimates.csv\n")
