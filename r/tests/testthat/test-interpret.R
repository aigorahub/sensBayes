test_that("discrimination interpretation explains both posterior chances", {
  fit <- discrim_bayes(18, 30, method = "triangle", hdi_prob = .8)
  text <- interpret(fit, delta = 1)
  expect_match(text, "triangle")
  expect_match(text, "80% highest-density interval")
  expect_match(text, sprintf("%.3g%%", 100 * prob_different(fit, 1)), fixed = TRUE)
  expect_match(text, sprintf("%.3g%%", 100 * prob_similar(fit, 1)), fixed = TRUE)
  expect_match(interpret(fit, prob = .95), "95% highest-density interval")
  expect_match(interpret(fit, delta = 7), "strongly supports a difference too small")
  criterion <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20)
  expect_match(interpret(criterion), "A-not-A")
  signed <- discrim_bayes(method = "AnotA", x1 = 3, n1 = 20, x2 = 17, n2 = 20,
                          dprime_prior = prior_normal())
  expect_match(interpret(signed), "below the directional cutoff")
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
  expect_error(interpret(fit, prob = NA_real_), "prob")
  soft <- list(items = c("A", "B"), permutations = list(c("A", "B")),
               probs = 1, weight = .5)
  mixed <- ranking_bayes(list(c("A", "B"), c("B", "A")), soft_pmfs = list(soft))
  expect_match(interpret(mixed), "weighted soft rankings")
  soft$weight <- 0
  human <- ranking_bayes(list(c("A", "B"), c("B", "A")), soft_pmfs = list(soft))
  expect_false(grepl("soft rankings", interpret(human), fixed = TRUE))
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
