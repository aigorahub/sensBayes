.skip_without_cmdstan <- function() {
  testthat::skip_on_cran()
  override <- Sys.getenv("CMDSTAN")
  if (nzchar(override) && !dir.exists(override)) testthat::skip("CmdStan installation unavailable")
  testthat::skip_if_not_installed("cmdstanr")
  path <- tryCatch(cmdstanr::cmdstan_path(), error = function(e) "")
  if (!nzchar(path) || !dir.exists(path)) testthat::skip("CmdStan installation unavailable")
}

.ranking_smoke <- function(expr) {
  withCallingHandlers(expr, warning = function(e) {
    if (startsWith(conditionMessage(e), "MCMC diagnostics:")) invokeRestart("muffleWarning")
  })
}

test_that("Stan ranked aggregate fits use both ragged block sizes", {
  .skip_without_cmdstan()
  rows <- list(c("a", "b", "c"), c("c", "a", "b"), c("a", "b"), c("b", "a"))
  counts <- c(44, 11, 12, 4)
  data <- sensBayes:::.ranking_prepare(rows, counts, NULL, NULL, NULL, NULL, "equal", "low_to_high")
  flat <- sensBayes:::.ranking_stan_data(data, 2.5, .5, 2)
  expect_identical(as.integer(flat$block_t), c(2L, 3L))
  expect_identical(as.integer(flat$size_n_states), c(4L, 12L))
  expect_equal(flat$n_edges_total, 14L)
  expect_true(flat$layer_start[1L] < flat$layer_start[2L])
  fit <- .ranking_smoke(ranking_bayes(rows, counts, backend = "cmdstan", iter_warmup = 150,
                       iter_sampling = 200, chains = 2, seed = 621))
  exact <- ranking_bayes(rows, counts)
  expect_identical(fit$engine, "cmdstan")
  expect_false(fit$is_hierarchical)
  expect_lt(max(abs(fit$product_summary$mean - exact$product_summary$mean)), .15)
  expect_identical(fit$diagnostics$divergences, 0L)
  expect_identical(fit$diagnostics$num_divergent, 0L)
  expect_null(fit$r_summary)
  expect_false("mu[1]" %in% fit$diagnostics$summary_table$variable)
})

test_that("Stan hierarchical rankings lazily compile and accept soft subject rows", {
  .skip_without_cmdstan()
  rows <- list(c("a", "b", "c"), c("c", "a", "b"), c("a", "b"))
  soft <- list(items = c("a", "b"), permutations = list(c("b", "a")), probs = 1,
               subject_id = "subject-2")
  fit <- .ranking_smoke(hierarchical_ranking_bayes(
    rows, subject_id = c("subject-1", "subject-1", "subject-2"), counts = c(44, 11, 12),
    soft_pmfs = list(soft), iter_warmup = 150, iter_sampling = 200, chains = 2, seed = 622
  ))
  expect_true(fit$is_hierarchical)
  expect_true(fit$is_weighted_likelihood)
  expect_equal(nrow(fit$subject_summary), 6L)
  expect_identical(fit$diagnostics$divergences, 0L)
  expect_identical(fit$diagnostics$num_divergent, 0L)
  expect_gt(fit$tau_mu_summary$mean, 0)
  expect_false("mu_subject[1,1]" %in% fit$diagnostics$summary_table$variable)
})


test_that("free CmdStan steps produce normalized posterior predictive probabilities", {
  .skip_without_cmdstan()
  paths <- rbind(c("a", "b", "c"), c("c", "a", "b"), c("b", "c", "a"))
  fit <- .ranking_smoke(ranking_bayes(paths, counts = c(18, 11, 5), dependency = "free",
                       backend = "cmdstan", iter_warmup = 150, iter_sampling = 200,
                       chains = 2, seed = 623))
  expect_identical(fit$dependency, "free")
  expect_true(all(is.finite(fit$predicted_probs$probability)))
  expect_equal(sum(fit$predicted_probs$probability), 1, tolerance = 1e-13)
})

# Choices below are 1-based permutation indices from NumPy default_rng.
# Seeds 2027 and 2028 and their sampling order are shared with test_ranking.py.
.ranking_benchmark_data <- function() {
  products <- as.character(1:8)
  table <- ennis2013_table3()
  table$source <- NULL
  table$reference <- "1"
  table$dependency <- "free"
  fig <- table
  fig$counts <- c(10, 11, 7, 20, 13, 16, 12, 17, 12, 24, 10, 27,
                  14, 19, 15, 33, 27, 46, 20, 24, 20, 41, 30, 44)
  gifts <- mckeon_gifts()
  gifts$source <- NULL
  gifts$reference <- "1"
  gifts$dependency <- "free"
  paths <- sensBayes:::.ranking_permutations(4L)
  tetrad_choices <- c(
    1L, 6L, 1L, 7L, 6L, 11L, 3L, 9L, 7L, 1L, 1L, 3L, 15L, 1L,
    17L, 9L, 9L, 1L, 7L, 9L, 18L, 1L, 1L, 23L, 11L, 3L, 1L, 7L,
    15L, 1L, 8L, 1L, 7L, 1L, 23L, 1L, 2L, 7L, 7L, 1L, 1L, 1L,
    1L, 7L, 1L, 7L, 15L, 7L, 2L, 7L, 9L, 2L, 4L, 1L, 7L, 1L,
    7L, 9L, 7L, 1L, 1L, 17L, 8L, 1L, 14L, 6L, 3L, 13L, 3L, 9L,
    2L, 1L, 1L, 7L, 3L, 7L, 5L, 7L, 2L, 2L, 7L, 6L, 1L, 5L,
    1L, 15L, 1L, 3L, 2L, 3L, 7L, 7L, 1L, 3L, 7L, 5L, 13L, 2L,
    4L, 1L, 1L, 2L, 3L, 2L, 4L, 1L, 3L, 1L, 9L, 1L, 1L, 3L,
    1L, 3L, 1L, 7L, 6L, 2L, 1L, 1L, 7L, 1L, 13L, 2L, 15L, 1L,
    1L, 1L, 1L, 1L, 15L, 8L, 2L, 3L, 1L, 9L, 1L, 4L, 3L, 1L,
    23L, 4L, 2L, 9L, 1L, 3L, 22L, 16L, 2L, 7L, 13L, 23L, 1L, 7L,
    3L, 7L, 1L, 2L, 1L, 9L, 5L, 11L, 9L, 11L, 2L, 1L, 15L, 3L,
    17L, 5L, 3L, 11L, 8L, 1L, 1L, 3L, 2L, 1L, 2L, 8L, 23L, 7L,
    5L, 5L, 1L, 14L, 2L, 8L, 2L, 15L, 15L, 13L, 3L, 1L, 7L, 9L,
    1L, 2L, 6L, 1L, 7L, 1L, 4L, 1L, 13L, 2L, 2L, 4L, 6L, 3L,
    24L, 1L, 5L, 5L, 1L, 7L, 5L, 2L, 6L, 6L, 11L, 15L, 4L, 9L,
    1L, 5L, 1L, 9L, 7L, 18L, 21L, 15L, 2L, 4L, 8L, 8L, 7L, 3L,
    7L, 1L, 2L, 6L, 13L, 15L, 2L, 1L, 19L, 5L, 1L, 1L, 1L, 3L,
    7L, 7L, 13L, 1L, 11L, 1L, 2L, 1L, 21L, 8L, 7L, 11L, 15L, 8L,
    1L, 9L, 23L, 10L, 21L, 8L, 3L, 1L, 16L, 23L, 3L, 2L, 6L, 1L
  )
  panel_choices <- c(
    2L, 4L, 2L, 21L, 6L, 7L, 2L, 5L, 1L, 1L, 13L, 8L, 11L, 2L,
    2L, 7L, 7L, 1L, 7L, 11L, 1L, 1L, 24L, 9L, 21L, 7L, 1L, 3L,
    1L, 10L, 1L, 2L, 2L, 8L, 7L, 7L, 9L, 3L, 5L, 7L, 21L, 7L,
    15L, 3L, 1L, 10L, 1L, 1L, 1L, 4L, 7L, 1L, 4L, 6L, 13L, 1L,
    1L, 7L, 1L, 3L, 13L, 13L, 7L, 16L, 14L, 15L, 15L, 13L, 10L, 13L,
    15L, 13L, 13L, 3L, 20L, 3L, 2L, 5L, 15L, 3L, 21L, 9L, 15L, 3L,
    1L, 7L, 1L, 6L, 3L, 7L, 13L, 9L, 9L, 7L, 24L, 15L, 3L, 1L,
    9L, 1L, 3L, 9L, 3L, 7L, 3L, 4L, 9L, 8L, 5L, 8L, 11L, 12L,
    8L, 16L, 3L, 23L, 11L, 1L, 2L, 9L, 3L, 1L, 7L, 3L, 3L, 1L,
    3L, 1L, 1L, 3L, 15L, 1L, 1L, 3L, 3L, 1L, 3L, 3L, 2L, 1L,
    1L, 3L, 1L, 3L, 1L, 1L, 4L, 1L, 1L, 3L, 7L, 8L, 8L, 11L,
    7L, 8L, 24L, 21L, 2L, 21L, 21L, 6L, 8L, 8L, 8L, 1L, 7L, 3L,
    3L, 1L, 7L, 9L, 9L, 8L, 13L, 3L, 3L, 1L, 1L, 1L, 11L, 18L,
    5L, 21L, 2L, 8L, 16L, 6L, 15L, 7L, 3L, 2L, 3L, 23L, 1L, 3L,
    1L, 1L, 7L, 3L, 3L, 4L, 4L, 3L, 13L, 3L, 21L, 1L, 5L, 1L,
    1L, 1L, 3L, 1L, 1L, 1L, 1L, 1L, 24L, 1L, 1L, 5L, 16L, 1L,
    3L, 19L, 6L, 15L, 17L, 3L, 3L, 13L, 14L, 1L, 17L, 6L, 20L, 13L,
    12L, 10L, 5L, 7L, 3L, 3L, 7L, 7L, 15L, 12L, 3L, 9L, 1L, 24L,
    3L, 3L, 3L, 19L, 2L, 3L, 2L, 3L, 2L, 6L, 5L, 6L, 6L, 3L,
    1L, 7L, 3L, 2L, 1L, 7L, 13L, 6L, 1L, 3L, 6L, 1L, 17L, 3L,
    4L, 4L, 12L, 7L, 3L, 2L, 3L, 19L, 7L, 12L, 6L, 8L, 8L, 1L,
    2L, 7L, 8L, 3L, 1L, 8L
  )
  wide_choices <- c(
    18679L, 128L, 5349L, 15925L, 7321L, 2595L, 5359L, 2039L, 8197L, 5767L, 361L, 15135L, 4875L, 301L,
    35L, 965L, 12049L, 28085L, 15867L, 5166L, 1075L, 815L, 7381L, 29L, 22047L, 33657L, 26865L, 2003L,
    10813L, 6061L, 7909L, 10369L, 12115L, 12757L, 151L, 5843L, 7706L, 12127L, 12652L, 6487L, 4675L, 1625L,
    1489L, 8787L, 5754L, 9325L, 1056L, 33398L, 18655L, 10399L, 25489L, 37759L, 4568L, 4825L, 24654L, 5022L,
    2431L, 3747L, 12265L, 3600L, 5505L, 31087L, 3107L, 1947L, 7705L, 162L, 38183L, 10801L, 5570L, 24519L,
    5763L, 223L, 1561L, 28070L, 24745L, 3267L, 6488L, 5422L, 10842L, 2289L
  )
  blocks <- utils::combn(products, 4L)
  tetrads <- lapply(seq_along(tetrad_choices), function(i) {
    blocks[paths[tetrad_choices[i], ], (i - 1L) %/% 4L + 1L]
  })
  panel <- matrix(products[paths[panel_choices, , drop = FALSE]], length(panel_choices), 4L)
  wide_paths <- sensBayes:::.ranking_permutations(8L)[wide_choices, ]
  wide <- matrix(products[wide_paths], nrow(wide_paths), 8L)
  list(
    table3 = table, fig2 = fig, gifts = gifts,
    separation = list(rankings = list(products[1:4]), counts = 30L, products = products[1:4]),
    tetrads = list(rankings = tetrads, products = products, reference = "mean"),
    panel = list(rankings = panel, products = products[1:4], reference = "1",
                 subject_id = rep(paste0("S", 1:20), each = 15L)),
    wide = list(rankings = wide, products = products, reference = "mean")
  )
}

.ranking_capture_stan <- function(append_fit) {
  compile <- sensBayes:::.get_compiled_stan_model
  function(...) {
    compiled <- compile(...)
    runs <- compiled$model
    compiled$model <- list(sample = function(...) {
      fit <- runs$sample(...)
      append_fit(fit)
      fit
    })
    compiled
  }
}

.ranking_benchmark_projection <- function(fit) {
  tab <- fit$diagnostics$summary_table
  mean <- fit$product_summary$mean
  se <- numeric(length(mean))
  params <- sprintf("mu[%d]", seq_along(mean))
  active <- params %in% tab$variable
  se[active] <- tab$mcse_mean[match(params[active], tab$variable)]
  if (fit$dependency == "free") {
    rows <- startsWith(fit$r_summary$parameter, "delta_")
    mean <- c(mean, fit$r_summary$mean[rows])
    se <- c(se, tab$mcse_mean[match(sprintf("delta[%d]", seq_len(sum(rows))), tab$variable)])
  }
  if (fit$is_hierarchical) {
    mean <- c(mean, fit$tau_mu_summary$mean)
    se <- c(se, tab$mcse_mean[match("tau_mu", tab$variable)])
  }
  list(mean = mean, se = se)
}

test_that("CmdStan reproduces the published and simulated ranking benchmarks", {
  .skip_without_cmdstan()
  captured <- NULL
  testthat::local_mocked_bindings(
    .get_compiled_stan_model = .ranking_capture_stan(function(fit) captured <<- fit),
    .package = "sensBayes"
  )
  inputs <- .ranking_benchmark_data()
  projections <- list()
  for (i in seq_along(inputs)) {
    case <- names(inputs)[i]
    fitter <- if (case == "panel") hierarchical_ranking_bayes else ranking_bayes
    fit <- do.call(fitter, c(inputs[[case]], list(
      backend = "cmdstan", iter_warmup = 1000L, iter_sampling = 1200L,
      chains = 4L, parallel_chains = 4L, seed = 5499L + i)))
    diag <- fit$diagnostics
    cat(sprintf("CmdStan %s: max R-hat %.5f, min ESS %.1f, divergences %d\n",
                case, diag$max_rhat, diag$min_ess_bulk, diag$divergences))
    expect_identical(diag$divergences, 0L)
    expect_lt(diag$max_rhat, 1.01)
    mu <- fit$product_summary
    thresholds <- fit$r_summary[seq_len(4L), ]
    if (case %in% c("table3", "fig2", "gifts")) {
      expect_gte(diag$min_ess_bulk, 400)
      if (case %in% c("table3", "fig2")) {
        truth_mu <- c(0, .2, .5, .75)
        truth_r <- c(0, .4, .7, 1)
        expect_lte(max(abs(mu$mean - truth_mu)), if (case == "table3") .06 else .20)
        expect_lte(max(abs(thresholds$mean - truth_r)), if (case == "table3") .08 else .20)
        expect_true(all(mu$hdi_low <= truth_mu & mu$hdi_high >= truth_mu))
        expect_true(all(thresholds$hdi_low <= truth_r & thresholds$hdi_high >= truth_r))
      }
      if (case == "fig2") {
        table <- ennis2013_table3()
        path <- vapply(fit$predicted_probs$permutation, paste0, collapse = "", FUN.VALUE = "")
        published <- apply(table$rankings, 1L, paste0, collapse = "")
        predicted <- 1000 * fit$predicted_probs$probability[match(published, path)]
        expect_gte(stats::cor(predicted, table$counts), .95)
        expect_lte(sqrt(mean((predicted - table$counts)^2)), 6)
      }
      if (case == "gifts") {
        expect_lte(max(abs(mu$mean - c(0, .313, .220, -.122))), .03)
        expect_lte(max(abs(thresholds$mean - c(0, .264, .514, 1))), .03)
        draws <- captured$draws(variables = "delta", format = "matrix")
        probability <- mean(draws[, "delta[1]"] < draws[, "delta[3]"])
        expect_gt(probability, .80)
        expect_lte(abs(probability - .868), .03)
        expect_gt(fit$correlation_matrix[1L, 2L], fit$correlation_matrix[3L, 4L])
      }
    }
    if (case == "tetrads") {
      truth <- seq(-1.05, 1.05, length.out = 8L)
      expect_gte(stats::cor(truth, mu$mean), .95)
      expect_lte(sqrt(mean((truth - mu$mean)^2)), .25)
    }
    if (case == "panel") {
      expect_lte(sqrt(mean((mu$mean - c(0, .4, .9, 1.5))^2)), .30)
      expect_lte(fit$tau_mu_summary$hdi_low, .5)
      expect_gte(fit$tau_mu_summary$hdi_high, .5)
    }
    expect_true(all(is.finite(as.matrix(mu[c("mean", "hdi_low", "hdi_high")]))))
    projections[[case]] <- .ranking_benchmark_projection(fit)
  }
  exchange <- Sys.getenv("SENSBAYES_RANKING_PARITY")
  if (nzchar(exchange)) jsonlite::write_json(projections, exchange, digits = 17, auto_unbox = TRUE)
})

test_that("R deterministic ranking benchmarks match the published likelihoods", {
  skip_on_cran()
  for (gift in c(FALSE, TRUE)) {
    data <- if (gift) mckeon_gifts() else ennis2013_table3()
    paths <- matrix(as.integer(data$rankings), nrow(data$rankings))
    terms <- function(theta) {
      mu <- c(0, theta[1:3])
      inc <- c(exp(theta[4:5]), 1)
      inc <- inc / sum(inc)
      log_mass <- apply(paths, 1L, function(p) sum(pnorm(diff(mu[p]) / sqrt(2 * inc), log.p = TRUE)))
      z <- log(sum(exp(log_mass)))
      list(objective = -sum(data$counts * (log_mass - z)), z = exp(z), r = cumsum(inc))
    }
    fit <- stats::optim(rep(0, 5), function(theta) terms(theta)$objective, method = "BFGS",
                       control = list(reltol = 1e-14, ndeps = rep(1e-5, 5)))
    ref <- if (gift) 2.718380 else 2.462409
    expect_lte(abs(terms(fit$par)$z - ref), 1e-5)
    if (gift) {
      expect_lte(max(abs(fit$par[1:3] - c(.309, .247, -.090))), 1e-3)
      expect_lte(max(abs(terms(fit$par)$r - c(.160, .339, 1))), 1e-3)
    }
  }
  for (t in c(2L, 4L, 6L, 8L, 10L, 12L)) {
    mu <- seq(-1, 1, length.out = t)
    inc <- rep(1 / (t - 1), t - 1L)
    oracle <- ranking_log_z(mu, inc)
    elapsed <- system.time({
      result <- replicate(80L, ranking_log_z(mu, inc))
    })[["elapsed"]]
    expect_true(all(result == oracle))
    cat(sprintf("R Held-Karp t=%d: %.6f ms\n", t, elapsed / 80L * 1000))
  }
})

test_that("public weighted soft rankings agree with the fractional likelihood", {
  ab <- c("a", "b")
  ba <- rev(ab)
  base <- ranking_bayes(list(ab, ba), counts = c(12, 8))
  weighted <- function(w) {
    soft <- list(items = ab, permutations = list(ab, ba), probs = c(.1, .9), weight = w)
    ranking_bayes(list(ab, ba), counts = c(12, 8), soft_pmfs = list(soft))
  }
  scores <- vapply(c(0, .25, 1), function(w) {
    fit <- weighted(w)
    if (w == 0) expect_identical(fit, base)
    pdf <- sensBayes:::.ranking_m2(12 + .1*w, 8 + .9*w, 2.5, NULL, refinement = 4L)
    stats <- sensBayes:::.ranking_interval(pdf, .95)
    expect_lt(abs(fit$product_summary$mean[2L] - stats["mean"]), 1e-11)
    expect_lt(abs(fit$product_summary$sd[2L] - stats["sd"]), 1e-11)
    expect_lt(abs(fit$log_marginal_likelihood - pdf$evidence), 1e-11)
    z <- pdf$nodes / sqrt(2)
    score <- sum(pdf$weights * (.1 * pnorm(z, log.p = TRUE) + .9 * pnorm(-z, log.p = TRUE)))
    h <- 1e-4
    tail <- weighted(w+h)$log_marginal_likelihood
    slope <- if (w > 0) {
      (tail - weighted(w-h)$log_marginal_likelihood) / (2*h)
    } else {
      (-3*fit$log_marginal_likelihood + 4*tail - weighted(2*h)$log_marginal_likelihood) / (2*h)
    }
    expect_lt(abs(slope - score), 1e-8)
    score
  }, numeric(1L))
  expect_true(all(diff(scores) > 0))
  expect_lt(max(abs(scores - c(-.90083180535, -.88773191458, -.85150295265))), 1e-10)
})

test_that("a free hierarchical CmdStan fit warns when only one chain is run", {
  .skip_without_cmdstan()
  paths <- rbind(c("a", "b", "c"), c("c", "a", "b"), c("b", "c", "a"), c("a", "c", "b"))
  expect_warning(
    fit <- hierarchical_ranking_bayes(
      paths, subject_id = factor(c("S1", "S1", "S2", "S2")), counts = c(18,11,5,7),
      dependency = "free", chains = 1L, iter_warmup = 300L, iter_sampling = 200L,
      adapt_delta = .99, seed = 633
    ),
    "MCMC diagnostics: .*R-hat is undefined"
  )
  expect_identical(unique(fit$subject_summary$subject_id), c("S1", "S2"))
  expect_equal(sum(fit$predicted_probs$probability), 1, tolerance = 1e-13)
  expect_true("mcse_sd" %in% names(fit$diagnostics$summary_table))
  expect_type(fit$diagnostics$divergences, "integer")
  expect_identical(fit$diagnostics$num_divergent, fit$diagnostics$divergences)
  expect_gte(fit$diagnostics$divergences, 0L)
})
