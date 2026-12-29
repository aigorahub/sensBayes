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
  tiny <- fit
  tiny$lrt_p <- 1.72e-15
  expect_match(interpret(tiny), "is < 0.001.", fixed = TRUE)
  expect_false(grepl("1.72e-15", interpret(tiny), fixed = TRUE))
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
  fit$mu_prior_is_nonnegative <- TRUE
  fit$draws <- data.frame(dprime_pop = c(.7, rep(1.5, 9999)))
  expect_match(interpret(fit), "above it is >99.9%", fixed = TRUE)
  expect_match(interpret(fit), "below it is <0.1%", fixed = TRUE)
  expect_match(interpret(fit, delta = .1), "above it is 100%", fixed = TRUE)
  expect_match(interpret(fit, delta = .1), "below it is 0%", fixed = TRUE)
  fit$draws$dprime_pop <- c(rep(.7, 501), rep(1.5, 9499))
  expect_match(interpret(fit), "leans toward")
  expect_match(interpret(fit), "above it is 94.99%", fixed = TRUE)
  fit$draws$dprime_pop <- c(rep(.7, 2001), rep(1.5, 7999))
  expect_match(interpret(fit), "inconclusive")
  expect_match(interpret(fit), "above it is 79.99%", fixed = TRUE)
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

test_that("interpret explains probabilities forced by prior or model support", {
  fit <- discrim_bayes(0, 30, method = "triangle", dprime_prior = prior_uniform(2, 3))
  for (delta in c(1, 2, 3, 4)) {
    text <- interpret(fit, delta)
    above <- if (delta <= 2) 100 else 0
    expect_match(text, sprintf("support forces these probabilities to %d%% above", above),
                 fixed = TRUE)
    expect_match(text, sprintf("and %d%% below it", 100 - above), fixed = TRUE)
    expect_false(grepl("strongly supports|leans toward", text))
  }
  fit <- discrim_bayes(12, 24)
  fit$is_hierarchical <- TRUE
  fit$draws <- data.frame(dprime_pop = c(.7, .8, 1.2, 1.4))
  fit$mu_prior_is_nonnegative <- TRUE
  text <- interpret(fit, .5)
  expect_match(text, "support forces these probabilities to 100% above", fixed = TRUE)
  expect_false(grepl("strongly supports|leans toward", text))
  fit$mu_prior_is_nonnegative <- FALSE
  expect_false(grepl("support forces", interpret(fit, .5), fixed = TRUE))
})

test_that("interpret flags nonnegative preference and reversed A-not-A", {
  text <- interpret(discrim_bayes(method = "twoac", data = c(90, 0, 10)))
  expect_match(text, "The nonnegative prior excludes preference for A.", fixed = TRUE)
  expect_match(text, "More respondents chose A than B.", fixed = TRUE)
  expect_match(text, "Refit with prior_normal(0, 1.5)", fixed = TRUE)
  expect_false(grepl("too small to matter", text, fixed = TRUE))
  fit <- discrim_bayes(method = "anota", x1 = 5, n1 = 40, x2 = 30, n2 = 40)
  text <- interpret(fit)
  expect_match(text, "The hit rate is lower than the false-alarm rate.", fixed = TRUE)
  expect_match(text, "Check the sample labels or refit with a signed Normal prior.", fixed = TRUE)
  expect_false(grepl("too small to matter", text, fixed = TRUE))
})

test_that("displayed ranking and assurance probabilities preserve decision comparisons", {
  fit <- ranking_bayes(list(c("A", "B"), c("B", "A")), counts = c(12, 8))
  for (chance in c(.7999, .9499)) {
    fit$product_summary$prob_best <- c(1 - chance, chance)
    expect_match(interpret(fit), sprintf("best (%.2f%%)", 100 * chance), fixed = TRUE)
  }
  accepted <- vapply(0:1, function(k) prob_different(discrim_bayes(k, 1, method = "twoafc"), 1) >= .5,
                     logical(1L))
  p <- sum(stats::dbinom((0:1)[accepted], 1, psi(1.19, "twoafc")))
  expect_equal(p, 0.79995403716732, tolerance = 1e-12)
  expect_identical(sensBayes:::.interpret_percent(p, cutoffs = .8), "79.9954%")
  p <- sum(stats::dbinom((0:1)[accepted], 1, psi(1.192, "twoafc")))
  expect_equal(p, 0.8003497821662815, tolerance = 1e-12)
  expect_identical(sensBayes:::.interpret_percent(p, cutoffs = .8002), "80.035%")
  expect_identical(sensBayes:::.interpret_percent(.80020001, cutoffs = .8002), "80.02%")
  expect_identical(sensBayes:::.interpret_percent(.79999999, cutoffs = .8),
                   "just below 80%")
})

test_that("an atomic historical prior carries the internal-use note", {
  past <- data.frame(correct = c(17, 19, 18, 20, 18), total = 30)
  history <- prior_from_history(past, "tetrad", max_components = 1L, robust_weight = 0, l1_tol = .5)
  expect_identical(history$prior$family, "truncated_normal")
  for (prior in list(history$prior, history$map_prior)) {
    fit <- discrim_bayes(16, 31, method = "tetrad", dprime_prior = prior)
    expect_true(isTRUE(attr(fit$priors$d_prime, "from_history")))
    expect_match(interpret(fit), "internal R&D decisions only", fixed = TRUE)
  }
})

test_that("disjoint prior support forces the magnitude above the threshold", {
  prior <- prior_mixture(list(prior_uniform(-3, -2), prior_uniform(2, 3)), c(.5, .5))
  fit <- discrim_bayes(method = "twoac", data = c(5, 0, 5), dprime_prior = prior)
  text <- interpret(fit, delta = 1)
  expect_match(text, "The prior support forces these probabilities to 100% above", fixed = TRUE)
  expect_match(text, "the magnitude of d-prime above it is 100%", fixed = TRUE)
  expect_false(grepl("strongly supports|leans toward", text))
})

test_that("integration bounds can force an outcome with an unbounded prior", {
  expect_warning(fit <- discrim_bayes(2, 30, dprime_bounds = c(0, .5)),
                 "mass outside integration bounds")
  text <- interpret(fit, delta = 1)
  expect_match(text, "The integration bounds force these probabilities to 0% above", fixed = TRUE)
  expect_match(text, "and 100% below it", fixed = TRUE)
  expect_false(grepl("strongly supports|leans toward", text))
})

test_that("numerical saturation does not imply exact posterior endpoints", {
  fit <- discrim_bayes(method = "twoac", data = c(900, 5, 3), dprime_prior = prior_normal(0, 1.5))
  text <- interpret(fit)
  expect_match(text, "above it is >99.9%", fixed = TRUE)
  expect_match(text, "below it is <0.1%", fixed = TRUE)
  expect_match(text, "favoring A is >99.9%", fixed = TRUE)
  expect_match(text, "favoring B is <0.1%", fixed = TRUE)
  expect_false(grepl("100%| 0%|forces", text))
})


test_that("one past study uses singular wording", {
  expect_warning(history <- prior_from_history(data.frame(correct = 17, total = 30),
                 "tetrad", max_components = 1L, l1_tol = .5), "fewer than three")
  expect_match(interpret(history), "1 past study.", fixed = TRUE)
})
