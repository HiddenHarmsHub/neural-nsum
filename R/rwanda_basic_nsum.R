# Basic NSUM (Killworth) estimates for the four ESPHS hidden populations, using
# networkreporting's rescaled bootstrap. Fixes to legacy/rwanda_basic_nsum.R:
#
#  1. The point estimate is now design-weighted (weights = "indweight"), to
#     match the weighted bootstrap. The legacy point estimate was unweighted
#     while the bootstrap was weighted, so the intervals were centred on a
#     different estimator.
#  2. d.hat.vals is passed as the column name "d.hat", as in the networkreporting
#     vignette. The legacy code passed `quote(d.hat)`. Checked on 2026-11-30:
#     with the same seed this gives bootstrap intervals identical to the legacy
#     ones, so the change is cosmetic and was not a bug.
#
# Fix (1) alone explains why the legacy intervals did not contain their own point
# estimates (sex workers: 41,513 < 39,791; clients: 43,056 < 47,798). Weighted
# point estimates: sex workers 34,108; MSM 2,158; IDU 607; clients 35,100.
# Every 95% CI now contains its point estimate.
#
# Top-coding: by default, known-population responses are top-coded at 30, as
# in the vignette. Set TOPCODE <- Inf to switch it off. The Julia pipeline does
# not top-code by default (see NeuralNSUM.load_esphs(topcode = ...)), so set
# the two consistently when comparing.
#
# Run from the project root:  Rscript R/rwanda_basic_nsum.R
# Output: results/rwanda/basic_nsum_estimates.csv (+ a check that each CI covers its point estimate)

suppressPackageStartupMessages({
  library(networkreporting)
  library(surveybootstrap)
  library(plyr)
})

SEED     <- 20260501
NBOOT    <- as.integer(Sys.getenv("NBOOT", "1000"))
TOPCODE  <- as.numeric(Sys.getenv("TOPCODE", "30"))
TOT_POPN <- 10e6
set.seed(SEED)

data(example.survey, package = "networkreporting")
data(example.knownpop.dat, package = "networkreporting")
survey <- example.survey
cat("survey rows:", nrow(survey), " known pops:", nrow(example.knownpop.dat), "\n")

kp_names <- as.character(example.knownpop.dat$known.popn)
if (is.finite(TOPCODE)) {
  survey <- topcode.data(survey, vars = kp_names, max = TOPCODE)
}
kp.vec <- df.to.kpvec(example.knownpop.dat, kp.var = "known.popn", kp.value = "size")

# Degree estimates (Killworth scale-up), stored as a column so the bootstrap resamples them with their rows.
survey$d.hat <- kp.individual.estimator_(resp.data         = survey,
                                         known.populations = kp_names,
                                         total.kp.size     = sum(kp.vec),
                                         alter.popn.size   = TOT_POPN)$dbar.Fcell.F

hidden <- c("sex.workers", "msm", "idu", "clients")

point_estimates <- sapply(hidden, function(target) {
  nsum.estimator(survey.data     = survey,
                 d.hat.vals      = "d.hat",
                 total.popn.size = TOT_POPN,
                 y.vals          = target,
                 weights         = "indweight",
                 missing         = "complete.obs")$estimate
})

ci_per <- function(target) {
  # bootstrap.estimates evaluates its arguments in a non-standard scope, so
  # build the call with the target name substituted in literally.
  call_args <- list(
    survey.design   = quote(~ cluster + strata(region)),
    num.reps        = NBOOT,
    estimator.fn    = "nsum.estimator",
    weights         = "indweight",
    bootstrap.fn    = "rescaled.bootstrap.sample",
    survey.data     = quote(survey),
    d.hat.vals      = "d.hat",
    total.popn.size = TOT_POPN,
    y.vals          = target,
    missing         = "complete.obs",
    verbose         = FALSE
  )
  boot <- do.call(bootstrap.estimates, call_args)
  ests <- ldply(boot, function(x) data.frame(estimate = x$estimate))$estimate
  q <- quantile(ests, probs = c(0.025, 0.975), na.rm = TRUE)
  c(ci_lo = unname(q[1]), ci_hi = unname(q[2]), n_boot = sum(!is.na(ests)))
}

cat(sprintf("Bootstrap: %d reps x %d populations\n", NBOOT, length(hidden)))
boot_results <- t(sapply(hidden, ci_per))

out <- data.frame(
  population = hidden,
  point      = point_estimates,
  ci_lo      = boot_results[, "ci_lo"],
  ci_hi      = boot_results[, "ci_hi"],
  n_boot     = boot_results[, "n_boot"],
  total_popn = TOT_POPN,
  topcode    = TOPCODE,
  weighted   = TRUE,
  seed       = SEED,
  row.names  = NULL
)
out$covers_point <- out$ci_lo <= out$point & out$point <= out$ci_hi
print(out)
if (!all(out$covers_point)) warning("some bootstrap CIs do not contain their point estimate")

dir.create("results/rwanda", recursive = TRUE, showWarnings = FALSE)
write.csv(out, "results/rwanda/basic_nsum_estimates.csv", row.names = FALSE)
cat("Saved -> results/rwanda/basic_nsum_estimates.csv\n")
