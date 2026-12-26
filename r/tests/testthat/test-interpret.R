test_that("discrimination interpretation explains both posterior chances", {
  fit <- discrim_bayes(18, 30, method = "triangle", hdi_prob = .8)
  text <- interpret(fit, delta = 1)
  expect_match(text, "triangle")
  expect_match(text, "your threshold of 1 d-prime")
  expect_match(interpret(fit), "the default threshold of 1 d-prime")
  expect_match(text, "80% highest-density interval")
  expect_match(text, sprintf("%.3g%%", 100 * prob_different(fit, 1)), fixed = TRUE)
  expect_match(text, sprintf("%.3g%%", 100 * prob_similar(fit, 1)), fixed = TRUE)
  expect_match(interpret(fit, prob = .95), "95% highest-density interval")
  expect_match(interpret(fit, delta = 7), "strongly supports a difference too small")
  criterion <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20)
  expect_match(interpret(criterion), "A-not-A")
  signed <- discrim_bayes(method = "AnotA", x1 = 3, n1 = 20, x2 = 17, n2 = 20,
                          dprime_prior = prior_normal())
  expect_match(interpret(signed), "the magnitude of d-prime")
  expect_error(interpret(fit, delta = 0), "delta")
  expect_error(interpret(fit, delta = Inf), "delta")
  expect_error(interpret(fit, delta = TRUE), "delta")
  expect_error(interpret(fit, prob = 1), "prob")
  expect_error(interpret(fit, prob = NaN), "prob")
  expect_error(interpret(list()), "sensBayes")
})

test_that("history and conflict interpretations distinguish weights and disagreement", {
  studies <- data.frame(correct = c(10, 11, 12), total = c(25, 28, 30))
  history <- prior_from_history(studies, "tetrad", l1_tol = .2)
  text <- interpret(history)
  expect_match(text, "3 past studies")
  expect_match(text, "prior effective size")
  expect_match(text, "20% weight")
  expect_match(text, "internal R&D")
  unsafeguarded <- history
  unsafeguarded$robust_weight <- 0
  expect_match(interpret(unsafeguarded), "starts at zero weight and stays there")
  compatibility <- prior_conflict(history, 11, 28)
  disagreement <- prior_conflict(history, 28, 30)
  expect_match(interpret(compatibility), "did not flag")
  expect_match(interpret(disagreement), "strong disagreement")
  expect_match(interpret(compatibility), "80% before the new study")
  expect_match(interpret(disagreement), "Bayes factor")
  compatibility$level <- "mild"
  compatibility$p_predictive <- .08
  expect_match(interpret(compatibility), "prior predictive p-value is 8%", fixed = TRUE)
})

test_that("ranking interpretation distinguishes probability ties and mean leaders", {
  fit <- ranking_bayes(list(c("C", "A", "B"), c("B", "A", "C")), counts = c(10, 10),
                      products = c("A", "C", "B"), hdi_prob = .8)
  fit$product_summary$mean <- c(1, 0, 0)
  fit$product_summary$prob_best <- c(0, .5, .5)
  fit$engine <- "cmdstan"
  fit$is_hierarchical <- TRUE
  fit$diagnostics <- list(max_rhat = 1.02, divergences = 2)
  text <- interpret(fit)
  expect_match(text, "A has the highest estimated location")
  expect_match(text, "C, B tie for the highest chance of being best (50% each)", fixed = TRUE)
  expect_match(text, "Relative to A")
  expect_match(text, "80% credible interval")
  expect_match(text, "vary by subject")
  expect_match(text, "R-hat reached 1.02")
  expect_match(text, "2 divergent transitions")
  fit$hdi_prob <- .9999
  expect_match(interpret(fit), "99.99% credible interval", fixed = TRUE)
  fit$diagnostics <- list(n_chains = 4L, max_rhat = 1, divergences = 0L,
                          min_ess_bulk = 200, min_ess_tail = NaN)
  expect_match(interpret(fit), "effective sample size is below 400")
  expect_match(interpret(fit), "effective sample size is unavailable")
  expect_error(interpret(fit, prob = NA_real_), "prob")
  soft <- list(items = c("A", "B"), permutations = list(c("A", "B")),
               probs = 1, weight = .5)
  mixed <- ranking_bayes(list(c("A", "B"), c("B", "A")), soft_pmfs = list(soft))
  expect_match(interpret(mixed), "weighted soft rankings")
  expect_match(interpret(mixed), "weighted pseudo-likelihood")
  soft$weight <- 0
  human <- ranking_bayes(list(c("A", "B"), c("B", "A")), soft_pmfs = list(soft))
  expect_false(grepl("soft rankings", interpret(human), fixed = TRUE))
  expect_false(grepl("weighted pseudo-likelihood", interpret(human), fixed = TRUE))
})

test_that("likelihood interpretation reports valid tests and separates failure states", {
  separated <- ranking_mle(list(c("A", "B")), counts = 12)
  expect_match(interpret(separated), "separated")
  expect_match(interpret(separated), "ranking_bayes()", fixed = TRUE)
  data <- list(c("A", "B"), c("B", "A"))
  disconnected <- ranking_mle(data, counts = c(12, 8), products = c("A", "B", "C"))
  expect_match(interpret(disconnected), "compare products across groups")
  fit <- ranking_mle(data, counts = c(12, 8))
  expect_match(interpret(fit), "p-value for equal product locations")
  fit$dependency <- "free"
  expect_false(grepl("p-value", interpret(fit), fixed = TRUE))
  fit$converged <- FALSE
  fit$status <- "boundary_threshold"
  expect_match(interpret(fit), "approached zero")
  fit$status <- "unidentified_thresholds"
  expect_match(interpret(fit), "rank thresholds undetermined")
})

test_that("signed 2-AC probabilities use both tails and the correct direction", {
  for (favored in c("A", "B")) {
    counts <- if (favored == "A") c(90, 0, 10) else c(10, 0, 90)
    fit <- discrim_bayes(method = "twoac", data = counts, dprime_prior = prior_normal(0, 1.5))
    if (favored == "A") expect_gt(prob_similar(fit, 1), .9995)
    text <- interpret(fit)
    expect_match(text, "the magnitude of d-prime above it is >99.9%", fixed = TRUE)
    expect_match(text, "the chance below it is <0.1%", fixed = TRUE)
    expect_match(text, sprintf("favoring %s is >99.9%%", favored), fixed = TRUE)
    expect_match(text, "strongly supports a difference large enough to matter")
    expect_false(grepl("too small to matter", text, fixed = TRUE))
  }
})

test_that("percentage precision preserves endpoints and raw decision cutoffs", {
  fit <- discrim_bayes(12, 24)
  expect_match(interpret(fit, prob = .9999), "99.99% highest-density interval", fixed = TRUE)
  fit$mean <- 3.85e-17
  expect_match(interpret(fit), "mean estimate of d-prime is 0.", fixed = TRUE)
  fit$is_hierarchical <- TRUE
  fit$draws <- data.frame(dprime_pop = c(.5, rep(1.5, 9999)))
  expect_match(interpret(fit), "above it is >99.9%", fixed = TRUE)
  expect_match(interpret(fit), "below it is <0.1%", fixed = TRUE)
  expect_match(interpret(fit, delta = .1), "above it is 100%", fixed = TRUE)
  expect_match(interpret(fit, delta = .1), "below it is 0%", fixed = TRUE)
  fit$draws$dprime_pop <- c(rep(.5, 501), rep(1.5, 9499))
  expect_match(interpret(fit), "leans toward")
  fit$draws$dprime_pop <- c(rep(.5, 2001), rep(1.5, 7999))
  expect_match(interpret(fit), "inconclusive")
})

test_that("discrimination sampling uses chain counts and flags unavailable diagnostics", {
  fit <- discrim_bayes(12, 24)
  fit$is_hierarchical <- TRUE
  fit$draws <- data.frame(dprime_pop = rep(c(.6, .8, 1.2, 1.4), 4L),
                          .chain = rep(1:4, each = 4L))
  fit$diagnostics <- list(n_chains = 4L, max_rhat = 1, num_divergent = 0L,
                          min_ess_bulk = 200, min_ess_tail = 400)
  expect_match(interpret(fit), "effective sample size is below 400")
  fit$diagnostics$n_chains <- NULL
  expect_match(interpret(fit), "effective sample size is below 400")
  fit$diagnostics$max_rhat <- NaN
  fit$diagnostics$min_ess_bulk <- NaN
  fit$diagnostics$min_ess_tail <- NULL
  expect_match(interpret(fit), "R-hat is unavailable")
  expect_match(interpret(fit), "effective sample size is unavailable")
})

test_that("near-guessing history reports the predictive mean and spread", {
  studies <- data.frame(correct = c(10, 9, 11, 8, 10, 9), total = 30)
  history <- prior_from_history(studies, "tetrad", l1_tol = .2)
  expect_lt(history$hyper_summary$mu$mean, 0)
  text <- interpret(history)
  expect_match(text, "Before applying the safeguard")
  expect_match(text, "predicted d-prime for a new comparable study")
  expect_match(text, sprintf("mean of %.3g", history$map_summary$mean), fixed = TRUE)
  expect_match(text, sprintf("standard deviation of %.3g", history$map_summary$sd), fixed = TRUE)
  borrowed <- discrim_bayes(16, 31, method = "tetrad", dprime_prior = history$prior)
  expect_match(interpret(borrowed), "internal R&D decisions only", fixed = TRUE)
})

test_that("disconnected ranking fits refrain from naming an overall leader", {
  data <- list(c("A", "B"), c("B", "A"))
  expect_warning(fit <- ranking_bayes(data, counts = c(12, 8), products = c("A", "B", "C")),
                 "Disconnected comparison graph")
  expect_true(fit$disconnected)
  text <- interpret(fit)
  expect_match(text, "Cross-group comparisons rely on the prior")
  expect_false(grepl("best|highest estimated location|Relative to", text))
  weighted <- ranking_bayes(data, counts = c(12, 8), weights = c(.5, 1))
  expect_true(weighted$has_non_unit_weights)
  expect_false(weighted$has_soft_rankings)
  expect_match(interpret(weighted), "weighted pseudo-likelihood")
})
