test_that("assurance can select the first crossing or the final qualifying run", {
  setup <- list(method = "tetrad", design_prior = 0.5, delta = 1.5,
                criterion = "similarity", n_min = 10L, target_assurance = 0.8)
  first <- do.call(assurance, c(setup, list(n_max = 22L)))
  stable <- do.call(assurance, c(setup, list(n_max = 22L, require_stable = TRUE)))
  missed <- do.call(assurance, c(setup, list(n_max = 18L, require_stable = TRUE)))
  expect_true(first$reached_target)
  expect_identical(first$sample_size, 13L)
  expect_false(first$require_stable)
  expect_equal(first$assurance, 0.8193441993700176, tolerance = 1e-12)
  expect_true(stable$reached_target && stable$require_stable)
  expect_identical(stable$sample_size, 19L)
  expect_equal(stable$assurance, 0.8636585009610911, tolerance = 1e-12)
  expect_equal(stable$critical_k_range, c(0, 9))
  expect_false(missed$reached_target)
  expect_identical(missed$sample_size, 17L)
  expect_equal(missed$assurance, 0.8506396656584789, tolerance = 1e-12)
  expect_error(assurance(sample_size = 19L, require_stable = 1), "require_stable")
  expect_null(assurance(sample_size = 19L)$reached_target)
})

test_that("assurance rejects unresolved atoms and preserves the mass of narrow atoms", {
  options <- list(method = "tetrad", delta = 1, target_assurance = 0.8,
                  n_min = 29L, n_max = 30L, require_stable = TRUE)
  wide <- prior_uniform(0, 8)
  for (atom in list(prior_uniform(1, 1 + 1e-15), prior_normal(1, 1e-17),
                     prior_truncated_normal(1, 1e-17, 0, 8))) {
    design <- prior_mixture(list(wide, atom), c(.5, .5))
    expect_error(do.call(assurance, c(options, list(design_prior = design))),
                 "Design prior contains an unresolved component")
  }
  expected <- mean(vapply(list(wide, 1), function(prior) {
    assurance(method = "tetrad", sample_size = 30L, delta = 1,
              design_prior = prior)$assurance
  }, numeric(1L)))
  for (atom in list(prior_uniform(1, 1 + 1e-10), prior_truncated_normal(1, 1e-10, 0, 8))) {
    design <- prior_mixture(list(wide, atom), c(.5, .5))
    result <- do.call(assurance, c(options, list(design_prior = design)))
    expect_identical(result$sample_size, 30L)
    expect_false(result$reached_target)
    expect_lt(abs(result$assurance - expected), 1e-9)
    expect_lt(abs(result$assurance - 0.42635065), 1e-8)
  }
})

test_that("assurance reports disconnection only for the selected width row", {
  skip_on_cran()
  for (case in list(list("triangle", 4L, .36117114514, 25L),
                    list("tetrad", 6L, .51070487729, 12L))) {
    options <- list(method = case[[1L]], criterion = "hdi_width", max_hdi_width = 2,
                    n_max = 30L, target_assurance = .15, require_stable = TRUE)
    expect_no_warning(stable <- do.call(assurance, c(options, list(n_min = 10L))))
    expect_identical(stable$sample_size, 10L)
    expect_equal(stable$critical_k_range, c(0L, case[[2L]]))
    expect_lt(abs(stable$assurance - case[[3L]]), 1e-10)
    expect_no_warning(empty <- assurance(method = case[[1L]], criterion = "hdi_width",
                                         max_hdi_width = .001, sample_size = 10L))
    expect_equal(empty$assurance, 0)
    expect_null(empty$critical_k_range)
    caught <- testthat::capture_warnings(
      result <- do.call(assurance, c(options, list(n_min = case[[4L]]))))
    expect_length(caught, 1L)
    expect_match(caught, "disconnected")
    expect_identical(result$sample_size, case[[4L]])
    expect_null(result$critical_k_range)
    expect_gt(result$assurance, 0)
  }
})

test_that("assurance uses mixture weights conditional on the design window", {
  chance <- function(prior) {
    assurance(method = "tetrad", sample_size = 30L, delta = 1,
              design_prior = prior)$assurance
  }
  wide <- prior_uniform(0, 8)
  design <- prior_mixture(list(wide, prior_uniform(-1, 1)), c(.5, .5))
  expected <- (2 * chance(wide) + chance(prior_uniform(0, 1))) / 3
  expect_lt(abs(chance(design) - expected), 1e-12)
})

test_that("assurance names its own protocol restriction", {
  expect_error(assurance(method = "samediff", sample_size = 20L),
               "assurance.*requires a one-dimensional forced-choice protocol")
})
