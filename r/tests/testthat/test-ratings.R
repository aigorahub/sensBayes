# Fast CRAN-safe tests for Thurstonian ordered-category ratings MLE and validation.

test_that("standard ratings_mle satisfies reference and format invariance", {
  counts <- matrix(c(
    2, 4, 3, 5, 8, 5, 7,
    4, 5, 3, 2, 3, 1, 3,
    6, 5, 4, 3, 2, 2, 1
  ), nrow = 3, byrow = TRUE)
  fit_a <- ratings_mle(counts, products = c("A", "B", "C"), reference = "A", delta = 0.5)
  fit_b <- ratings_mle(counts, products = c("A", "B", "C"), reference = "B", delta = 0.5)
  fit_m <- ratings_mle(counts, products = c("A", "B", "C"), reference = "mean", delta = 0.5)

  expect_s3_class(fit_a, "sensbayes_ratings_mle")
  expect_true(fit_a$converged && fit_b$converged && fit_m$converged)
  expect_identical(fit_a$status, "ok")
  expect_null(fit_a$ideal_proportions)
  expect_equal(fit_a$n_params, 8L)

  for (other in list(fit_b, fit_m)) {
    expect_equal(fit_a$pairwise_summary$estimate, other$pairwise_summary$estimate, tolerance = 1e-12)
    expect_equal(fit_a$pairwise_summary$se, other$pairwise_summary$se, tolerance = 1e-12)
    expect_equal(fit_a$pairwise_summary$p_similar, other$pairwise_summary$p_similar, tolerance = 1e-12)
    expect_equal(fit_a$log_likelihood, other$log_likelihood, tolerance = 1e-12)
    expect_equal(fit_a$lrt_stat, other$lrt_stat, tolerance = 1e-12)
    expect_equal(fit_a$wald_stat, other$wald_stat, tolerance = 1e-12)
    expect_equal(fit_a$aic, other$aic, tolerance = 1e-12)
    expect_equal(fit_a$bic, other$bic, tolerance = 1e-12)
    expect_equal(fit_a$predicted_probs$predicted_prob, other$predicted_probs$predicted_prob, tolerance = 1e-12)
  }

  expect_lt(abs(sum(fit_m$product_summary$estimate)), 1e-12)
  expect_equal(fit_a$product_summary$estimate[1L], 0)
  expect_equal(fit_a$product_summary$se[1L], 0)
  expect_true(is.na(fit_a$product_summary$p_value[1L]))
  expect_equal(
    fit_b$boundary_summary$estimate,
    fit_a$boundary_summary$estimate - fit_a$product_summary$estimate[2L],
    tolerance = 1e-12
  )

  # Long data.frame and vector format invariance
  df_counts <- as.data.frame(counts)
  rownames(df_counts) <- c("A", "B", "C")
  colnames(df_counts) <- paste0("Cat", 1:7)
  fit_df <- ratings_mle(df_counts, reference = "A", delta = 0.5)
  expect_identical(fit_df$categories, paste0("Cat", 1:7))

  prod_vec <- rep(c("A", "B", "C"), times = rowSums(counts))
  rat_vec <- unlist(lapply(seq_len(nrow(counts)), function(i) rep(1:7, times = counts[i, ])))
  fit_long <- ratings_mle(data = data.frame(product = prod_vec, rating = rat_vec),
                          reference = "A", delta = 0.5)
  fit_vecs <- ratings_mle(product = prod_vec, rating = rat_vec, reference = "A", delta = 0.5)
  for (alt in list(fit_df, fit_long, fit_vecs)) {
    expect_equal(fit_a$product_summary$estimate, alt$product_summary$estimate, tolerance = 1e-12)
    expect_equal(fit_a$product_summary$se, alt$product_summary$se, tolerance = 1e-12)
    expect_equal(fit_a$log_likelihood, alt$log_likelihood, tolerance = 1e-12)
  }
})

test_that("ratings_mle matches exact analytical A-not-A and 2-AC MLEs", {
  # P=2, K=2 standard === A-not-A
  hits <- 16; n_a <- 20; fa <- 5; n_na <- 20
  counts <- matrix(c(n_na - fa, fa, n_a - hits, hits), nrow = 2, byrow = TRUE)
  fit <- ratings_mle(counts, products = c("Not-A", "A"))
  expect_true(fit$converged)
  p_a <- hits / n_a; p_na <- fa / n_na
  d_exact <- qnorm(p_a) - qnorm(p_na)
  tau_exact <- -qnorm(p_na)
  se_exact <- sqrt(
    p_a * (1 - p_a) / (n_a * dnorm(qnorm(p_a))^2) +
      p_na * (1 - p_na) / (n_na * dnorm(qnorm(p_na))^2)
  )
  expect_equal(fit$product_summary$estimate[2L], d_exact, tolerance = 1e-12)
  expect_equal(fit$product_summary$se[2L], se_exact, tolerance = 1e-12)
  expect_equal(fit$boundary_summary$estimate[1L], tau_exact, tolerance = 1e-12)

  # P=1, K=3 JAR === 2-AC
  fit_2ac <- ratings_mle(c(12, 18, 30), scale_type = "jar", delta = 0.5)
  expect_true(fit_2ac$converged)
  z_a <- qnorm(12 / 60); z_b <- qnorm(30 / 60)
  d_2ac <- (z_b - z_a) / sqrt(2)
  tau_2ac <- -(z_a + z_b) / sqrt(2)
  expect_equal(fit_2ac$product_summary$estimate[1L], d_2ac, tolerance = 1e-12)
  expect_equal(fit_2ac$boundary_summary$estimate, c(-tau_2ac, tau_2ac), tolerance = 1e-12)
  expect_equal(sum(fit_2ac$ideal_proportions$probability), 1, tolerance = 1e-13)
  expect_equal(fit_2ac$ideal_proportions$probability[1L],
               fit_2ac$ideal_proportions$probability[3L], tolerance = 1e-13)
})

test_that("JAR and relative scales report symmetric boundaries and ideal proportions", {
  fit_jar <- ratings_mle(c(10, 15, 20, 25, 18), scale_type = "jar", delta = 0.5)
  expect_true(fit_jar$converged)
  expect_identical(fit_jar$reference, "ideal")
  expect_equal(fit_jar$n_params, 3L)
  expect_equal(fit_jar$boundary_summary$estimate, -rev(fit_jar$boundary_summary$estimate), tolerance = 1e-13)
  expect_equal(fit_jar$boundary_summary$se, rev(fit_jar$boundary_summary$se), tolerance = 1e-13)
  expect_equal(fit_jar$ideal_proportions$probability, rev(fit_jar$ideal_proportions$probability), tolerance = 1e-13)
  expect_equal(sum(fit_jar$ideal_proportions$probability), 1, tolerance = 1e-13)
  expect_identical(fit_jar$pairwise_summary$product_b, "Ideal")

  counts_rel <- matrix(c(8, 14, 30, 15, 7, 4, 10, 22, 26, 18), nrow = 2, byrow = TRUE)
  fit_rel <- ratings_mle(counts_rel, products = c("Reference", "Variant"),
                         scale_type = "relative", delta = 0.5)
  expect_true(fit_rel$converged)
  expect_true("Reference (0)" %in% fit_rel$pairwise_summary$product_b)

  # Single empty extreme tail on JAR still converges
  fit_one_tail <- ratings_mle(c(0, 15, 20, 25, 18), scale_type = "jar")
  expect_true(fit_one_tail$converged)
  expect_equal(length(fit_one_tail$active_categories), 5L)
})

test_that("ratings_mle edge cases and status diagnostics match contract", {
  # Empty categories dropped with warning on standard scale; rating_mean preserved
  counts_emp <- matrix(c(0, 10, 0, 20, 10, 0, 20, 0, 10, 5), nrow = 2, byrow = TRUE)
  expect_warning(
    fit_emp <- ratings_mle(counts_emp, products = c("A", "B")),
    "Dropped empty rating categories"
  )
  expect_true(fit_emp$converged)
  expect_equal(fit_emp$dropped_categories, c(1L, 3L))
  expect_equal(fit_emp$active_categories, c(2L, 4L, 5L))
  expect_equal(fit_emp$product_summary$rating_mean[1L], (10 * 2 + 20 * 4 + 10 * 5) / 40, tolerance = 1e-12)

  # Fewer than 2 active categories -> insufficient_data
  expect_warning(
    fit_one <- ratings_mle(matrix(c(0, 20, 0, 0, 15, 0), nrow = 2, byrow = TRUE)),
    "Dropped empty"
  )
  expect_false(fit_one$converged)
  expect_identical(fit_one$status, "insufficient_data")

  # Zero-variance interior product converges
  fit_zvi <- ratings_mle(matrix(c(10, 10, 10, 0, 20, 0), nrow = 2, byrow = TRUE))
  expect_true(fit_zvi$converged)
  expect_lt(abs(fit_zvi$product_summary$estimate[2L]), 1e-10)

  # Zero-variance extreme product -> separated
  fit_zve <- ratings_mle(matrix(c(15, 5, 0, 20), nrow = 2, byrow = TRUE))
  expect_false(fit_zve$converged)
  expect_identical(fit_zve$status, "separated")

  # Complete & quasi-complete separation
  fit_sep <- ratings_mle(matrix(c(10, 10, 0, 0, 0, 0, 10, 10), nrow = 2, byrow = TRUE))
  expect_identical(fit_sep$status, "separated")
  fit_qsep <- ratings_mle(matrix(c(10, 10, 0, 0, 10, 10), nrow = 2, byrow = TRUE))
  expect_identical(fit_qsep$status, "separated")

  # JAR boundary & separation failures
  expect_identical(ratings_mle(c(10, 15, 0, 25, 18), scale_type = "jar")$status, "boundary")
  expect_identical(ratings_mle(c(0, 15, 20, 25, 0), scale_type = "jar")$status, "boundary")
  expect_identical(ratings_mle(c(0, 0, 20, 25, 18), scale_type = "jar")$status, "separated")
  expect_identical(ratings_mle(matrix(c(10, 10, 0, 0), nrow = 2, byrow = TRUE))$status, "insufficient_data")
})

test_that("soft_pmfs weight sweep, validation, S3 methods, and interpret work", {
  hard <- matrix(c(15, 10, 5, 10, 10, 10), nrow = 2, byrow = TRUE)
  base <- ratings_mle(hard, products = c("A", "B"))
  f0 <- ratings_mle(hard, products = c("A", "B"),
                    soft_pmfs = list(list(product = "B", probs = c(0.05, 0.15, 0.80), weight = 0)))
  expect_false(f0$is_weighted_likelihood)
  expect_equal(f0$product_summary$estimate, base$product_summary$estimate, tolerance = 1e-13)

  expect_warning(
    fw <- ratings_mle(hard, products = c("A", "B"), delta = 0.5,
                      soft_pmfs = list(list(product = "B", probs = c(0.05, 0.15, 0.80), weight = 15))),
    "pseudo-likelihood"
  )
  expect_true(fw$converged && fw$is_weighted_likelihood && fw$has_soft_ratings)
  expect_true(is.na(fw$aic) && is.na(fw$lrt_p))
  expect_gt(fw$product_summary$estimate[2L], base$product_summary$estimate[2L])

  # S3 methods & interpret
  expect_identical(summary(base), base$product_summary)
  expect_output(print(base), "Frequentist Thurstonian ratings MLE")
  expect_match(interpret(base), "B has the highest maximum likelihood estimate")
  expect_match(interpret(base), "p-value for equal product locations")
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  expect_invisible(plot(base))

  sep <- ratings_mle(matrix(c(15, 5, 0, 20), nrow = 2, byrow = TRUE))
  expect_match(interpret(sep), "separated")
  expect_match(interpret(sep), "ratings_bayes()", fixed = TRUE)

  # Input validation
  expect_error(ratings_mle(matrix(c(10, 10, 10, 10), nrow = 1), scale_type = "jar"), "odd number")
  expect_error(ratings_mle(c(10, 20, 10), scale_type = "jar", reference = "P1"), "reference cannot be set")
  expect_error(ratings_mle(matrix(c(10, 20, 10), nrow = 1), scale_type = "standard"), "at least 2 products")
  expect_error(ratings_mle(soft_pmfs = list(list(product = "A", probs = c(0.2, 0.2)))), "sum to 1")
  expect_error(
    hierarchical_ratings_bayes(product = c("A", "B"), rating = c(1, 2), subject_id = c("S1", "S1")),
    "at least two active subjects"
  )
  expect_error(
    ratings_mle(product = rep("P1", 5L), rating = c(2, 3, 4, 5, 7), scale_type = "jar"),
    "n_categories or categories"
  )
  fit_jar9 <- ratings_mle(
    product = rep("P1", 12L),
    rating = c(2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 7),
    n_categories = 9L,
    scale_type = "jar"
  )
  expect_equal(fit_jar9$categories, 1:9)
  fit_narrow <- ratings_mle(matrix(c(5000000, 1, 5000000, 4000000, 1, 6000000), nrow = 2, byrow = TRUE))
  expect_true(fit_narrow$converged && identical(fit_narrow$status, "ok"))
  bnd <- ratings_mle(c(10, 15, 0, 25, 18), scale_type = "jar")
  hits_rb <- gregexpr("ratings_bayes()", interpret(bnd), fixed = TRUE)[[1L]]
  expect_true(length(hits_rb) == 1L && hits_rb[1L] > 0L)
  expect_error(
    ratings_mle(product = c("A", "B"), rating = c(1, 5),
                soft_pmfs = list(list(product = "A", probs = c(0.2, 0.5, 0.3)))),
    "exceeds K=3"
  )
  expect_error(
    ratings_mle(product = c("A", "B"), rating = c(1, 1e12)),
    "positive integers"
  )

  expect_error(
    ratings_mle(data = data.frame(product = c("A", "B"), rating = c(1L, 2L), weight = c(1, 1), weights = c(2, 2))),
    "both 'weight' and 'weights'"
  )
  expect_error(
    ratings_mle(data = data.frame(product = c("A", "B"), rating = c(1L, 2L), count = c(1L, 1L), counts = c(2L, 2L))),
    "both 'count' and 'counts'"
  )

  jar_collide <- ratings_mle(
    matrix(c(4, 10, 6, 8, 9, 3), nrow = 2, byrow = TRUE),
    products = c("Ideal", "Ideal (0)"),
    scale_type = "jar"
  )
  expect_true(jar_collide$converged)
  pair_keys <- paste(jar_collide$pairwise_summary$product_a, jar_collide$pairwise_summary$product_b, sep = " | ")
  expect_equal(length(unique(pair_keys)), length(pair_keys))
  expect_true("Ideal | Ideal (0, 2)" %in% pair_keys)
  expect_true("Ideal (0) | Ideal (0, 2)" %in% pair_keys)

  huge <- ratings_mle(matrix(c(1e9, 1e9, 1e9 + 1, 1e9 - 1), nrow = 2, byrow = TRUE))
  expect_true(huge$converged)
  expect_lt(abs(huge$lrt_stat - 1e-9), 1e-12)

  prep <- sensBayes:::.ratings_prepare(
    product = c("A", "B", "A", "B"),
    rating = c(1L, 2L, 2L, 1L),
    subject_id = c("S1", "S1", "S2", "S2"),
    n_categories = 2L,
    hierarchical = TRUE
  )
  rep <- sensBayes:::.ratings_bayes_report(
    prep,
    deltas = matrix(0, nrow = 10L, ncol = 2L),
    boundaries = matrix(1, nrow = 10L, ncol = 1L),
    delta = 0.5,
    prob = 0.95,
    diagnostics = list(),
    tau_subject = rep(2, 10L),
    subject_shifts = matrix(0, nrow = 10L, ncol = 2L)
  )
  p_cat1 <- rep$predicted_probs$predicted_prob[
    rep$predicted_probs$product == "A" & rep$predicted_probs$category == 1L
  ]
  expect_equal(p_cat1, stats::pnorm(1 / sqrt(5)), tolerance = 1e-12)
})

test_that("non-unit human weights warn in both Bayesian ratings entry points", {
  testthat::local_mocked_bindings(.ratings_stan = function(data, ...) data)
  aggregate <- list(product = c("A", "B", "A", "B"), rating = c(1, 2, 2, 1),
                    weights = c(2, 1, 1, 1))
  expect_warning(fit <- do.call(ratings_bayes, aggregate),
                 "tempered cross-entropy pseudo-posterior")
  expect_true(fit$weighted && !fit$has_soft_ratings)
  expect_warning(fit <- do.call(hierarchical_ratings_bayes, c(aggregate,
    list(subject_id = c("S1", "S1", "S2", "S2")))),
    "tempered cross-entropy pseudo-posterior")
  expect_true(fit$weighted && !fit$has_soft_ratings)
})
