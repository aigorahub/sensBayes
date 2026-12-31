# CmdStan tests for Bayesian & hierarchical Thurstonian ordered-category ratings.

.skip_ratings_stan <- function() {
  testthat::skip_on_cran()
  override <- Sys.getenv("CMDSTAN")
  if (nzchar(override) && !dir.exists(override)) testthat::skip("CmdStan installation unavailable")
  testthat::skip_if_not_installed("cmdstanr")
  path <- tryCatch(cmdstanr::cmdstan_path(), error = function(e) "")
  if (!nzchar(path) || !dir.exists(path)) testthat::skip("CmdStan installation unavailable")
}

.ratings_smoke <- function(expr) {
  withCallingHandlers(expr, warning = function(e) {
    if (startsWith(conditionMessage(e), "MCMC diagnostics:")) invokeRestart("muffleWarning")
  })
}

test_that("Stan ratings_bayes fits standard, JAR, separated, and soft_pmfs cleanly", {
  .skip_ratings_stan()

  # Standard 3-product 5-category fit
  counts_std <- matrix(c(
    18, 12, 8, 5, 2,
    8, 14, 15, 10, 5,
    3, 6, 11, 16, 19
  ), nrow = 3, byrow = TRUE)
  fit <- ratings_bayes(
    counts_std, products = c("A", "B", "C"), reference = "A", delta = 0.5,
    chains = 4L, iter_warmup = 500L, iter_sampling = 1000L, seed = 901L
  )
  expect_s3_class(fit, "sensbayes_ratings_fit")
  expect_identical(fit$engine, "cmdstan")
  expect_false(fit$is_hierarchical)
  expect_equal(fit$diagnostics$divergences, 0L)
  expect_equal(fit$diagnostics$num_divergent, 0L)
  expect_lt(fit$diagnostics$max_rhat, 1.01)
  expect_gt(fit$diagnostics$min_ess_bulk, 400)
  expect_gt(fit$diagnostics$min_ess_tail, 400)
  expect_equal(fit$pairwise_summary$prob_similar + fit$pairwise_summary$prob_different,
               rep(1, 3), tolerance = 1e-13)
  expect_match(interpret(fit), "C has the highest estimated location")
  expect_match(interpret(fit), "largest chance of rating highest", fixed = TRUE)
  expect_identical(summary(fit), fit$product_summary)
  expect_output(print(fit), "Bayesian Thurstonian ratings")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_invisible(plot(fit))

  # Exact 2-AC equivalence: P=1, K=3 JAR === discrim_bayes(..., method = "twoac")
  twoac_ref <- discrim_bayes(
    method = "twoac", data = c(12L, 18L, 30L),
    dprime_prior = prior_normal(0, 2.5), tau_prior = prior_half_normal(2.0),
    dprime_bounds = c(-12, 12), tau_bounds = c(1e-6, 12)
  )
  jar_fit <- ratings_bayes(
    c(12L, 18L, 30L), scale_type = "jar",
    dprime_prior = prior_normal(0, 2.5), tau_prior = prior_half_normal(2.0),
    chains = 4L, iter_warmup = 600L, iter_sampling = 1200L, seed = 902L
  )
  expect_equal(jar_fit$diagnostics$divergences, 0L)
  expect_lt(jar_fit$diagnostics$max_rhat, 1.01)
  expect_lt(abs(jar_fit$product_summary$mean[1L] - twoac_ref$mean), 0.025)
  expect_lt(abs(jar_fit$product_summary$sd[1L] - twoac_ref$sd), 0.02)
  expect_lt(abs(jar_fit$boundary_summary$mean[2L] - twoac_ref$tau_summary$mean), 0.02)
  expect_equal(sum(jar_fit$ideal_proportions$mean), 1, tolerance = 1e-6)

  # A-not-A equivalence at P=2, K=2
  anota_ref <- discrim_bayes(
    method = "anota", hits = 80L, n_a = 100L, false_alarms = 25L, n_not_a = 100L,
    dprime_prior = prior_normal(0, 2.5), tau_prior = prior_normal(0, 2.0),
    dprime_bounds = c(-12, 12), tau_bounds = c(-10, 10)
  )
  ord_fit <- ratings_bayes(
    matrix(c(75L, 25L, 20L, 80L), nrow = 2, byrow = TRUE),
    products = c("Not-A", "A"),
    dprime_prior = prior_normal(0, 2.5), tau_prior = prior_normal(0, 2.0),
    chains = 4L, iter_warmup = 600L, iter_sampling = 1200L, seed = 903L
  )
  expect_equal(ord_fit$diagnostics$divergences, 0L)
  expect_lt(ord_fit$diagnostics$max_rhat, 1.01)
  expect_lt(abs(ord_fit$product_summary$mean[2L] - anota_ref$mean), 0.03)
  expect_lt(abs(ord_fit$product_summary$sd[2L] - anota_ref$sd), 0.02)

  # Separated + empty category handled cleanly with finite HDIs
  sep_counts <- matrix(c(12L, 8L, 0L, 0L, 0L, 0L, 0L, 0L, 10L, 10L), nrow = 2, byrow = TRUE)
  sep_fit <- .ratings_smoke(ratings_bayes(
    sep_counts, products = c("Low", "High"),
    chains = 2L, iter_warmup = 400L, iter_sampling = 500L, seed = 904L
  ))
  expect_equal(sep_fit$diagnostics$divergences, 0L)
  expect_true(all(is.finite(sep_fit$product_summary$hdi_low)))
  expect_true(all(is.finite(sep_fit$product_summary$hdi_high)))
  expect_equal(nrow(sep_fit$boundary_summary), 4L)
  expect_gt(sep_fit$product_summary$mean[2L], 1.0)

  # Soft PMF weight sweep
  hard <- matrix(c(15L, 10L, 5L, 12L, 10L, 8L), nrow = 2, byrow = TRUE)
  f0 <- .ratings_smoke(ratings_bayes(
    hard, products = c("A", "B"),
    soft_pmfs = list(list(product = "B", probs = c(0.05, 0.15, 0.80), weight = 0)),
    chains = 2L, iter_warmup = 300L, iter_sampling = 400L, seed = 905L
  ))
  expect_warning(f1 <- .ratings_smoke(ratings_bayes(
    hard, products = c("A", "B"),
    soft_pmfs = list(list(product = "B", probs = c(0.05, 0.15, 0.80), weight = 15)),
    chains = 2L, iter_warmup = 300L, iter_sampling = 400L, seed = 906L
  )), "tempered cross-entropy pseudo-posterior")
  expect_false(f0$is_weighted_likelihood)
  expect_true(f1$is_weighted_likelihood && f1$has_soft_ratings)
  expect_gt(f1$product_summary$mean[2L], f0$product_summary$mean[2L] + 0.2)
  expect_match(interpret(f1), "weighted soft ratings")
})

test_that("Stan hierarchical_ratings_bayes models subject scale-usage shifts", {
  .skip_ratings_stan()
  set.seed(2026L)
  n_subj <- 12L
  true_deltas <- c(0, 0.7, 1.6)
  true_bounds <- c(-1.2, -0.3, 0.5, 1.4)
  true_u <- rnorm(n_subj, 0, 0.75)
  rows <- list()
  for (s in seq_len(n_subj)) {
    for (p_idx in 1:3) {
      x <- rnorm(3L, true_deltas[p_idx] + true_u[s], 1)
      cats <- findInterval(x, true_bounds) + 1L
      rows[[length(rows) + 1L]] <- data.frame(
        subject_id = paste0("S", s),
        product = c("A", "B", "C")[p_idx],
        rating = cats,
        stringsAsFactors = FALSE
      )
    }
  }
  df <- do.call(rbind, rows)
  soft <- list(list(product = "C", probs = c(0.05, 0.1, 0.2, 0.3, 0.35),
                    weight = 0.5, subject_id = "S1"))

  expect_warning(fit <- hierarchical_ratings_bayes(
    data = df, products = c("A", "B", "C"), n_categories = 5L,
    soft_pmfs = soft, delta = 0.5,
    chains = 4L, iter_warmup = 600L, iter_sampling = 1000L, seed = 910L
  ), "tempered cross-entropy pseudo-posterior")
  expect_true(fit$is_hierarchical && fit$is_weighted_likelihood)
  expect_equal(fit$diagnostics$divergences, 0L)
  expect_lt(fit$diagnostics$max_rhat, 1.01)
  expect_equal(nrow(fit$subject_summary), n_subj)
  expect_gt(fit$tau_subject_summary$mean, 0.2)
  expect_lt(fit$product_summary$mean[2L], fit$product_summary$mean[3L])
  expect_match(interpret(fit), "vary by subject")
})
