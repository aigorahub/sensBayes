test_that("multidimensional links, tail slopes and validation agree with the model", {
  x <- seq(0, 8, length.out = 651L)
  expect_equal(psi(x, "tetrad", 2), 1 - exp(-x^2 / 4) + exp(-x^2 / 3) / 3,
               tolerance = 1e-13)
  for (dim in 2:3) {
    for (method in c("tetrad", "triangle", "duotrio")) {
      spec <- get_surrogate_spec(method, dim)
      expect_gte(length(spec$coeffs), 33L)
      expect_true(all(diff(psi(x, method, dim)) >= 0))
      expect_equal(psi(x, method, dim), -expm1(log1m_psi(x, method, dim)),
                   tolerance = 1e-13)
      h <- 1e-5
      expect_equal(diff(log1m_psi(c(8 - h, 8, 8 + h), method, dim)) / h,
                   rep(-spec$tail_rate, 2L), tolerance = 4e-6)
      expect_true(is.finite(log1m_psi(1000, method, dim)))
    }
  }
  for (dim in list(TRUE, 0L, 4L, 1.5, "2", NA_real_)) {
    expect_error(psi(1, "tetrad", dim), "integer")
  }
  for (method in c("twoafc", "threeafc", "anota", "twoac")) {
    expect_error(discrim_bayes(20, 30, method, dim = 2), "requires dim=1")
  }
  expect_error(discrim_bayes(20, 30, "hexad", dim = 2), "hexad is not yet supported")
})

test_that("same-different chi-square probabilities include stable extreme tails", {
  d <- c(0, 2.5, 5)
  tau <- c(.02, 2, 20)
  for (dim in 1:3) {
    response <- .samediff_response_logs(d, tau, dim)
    if (dim == 1L) {
      expect_equal(exp(response[[1L]]), 2 * pnorm(tau / sqrt(2)) - 1,
                   tolerance = 1e-14)
      expect_equal(exp(response[[3L]]),
                   pnorm((tau - d) / sqrt(2)) - pnorm((-tau - d) / sqrt(2)),
                   tolerance = 1e-14)
    }
    expect_equal(exp(response[[1L]]) + exp(response[[2L]]), rep(1, 3L))
    expect_equal(exp(response[[3L]]) + exp(response[[4L]]), rep(1, 3L))
    tails <- .samediff_response_logs(c(90, 3), c(1, 80), dim)
    expect_true(is.finite(tails[[3L]][1L]) && tails[[3L]][1L] < -1900)
    expect_true(is.finite(tails[[4L]][2L]) && tails[[4L]][2L] < -1400)
  }
})

test_that("multidimensional fits and historical priors track dimension", {
  for (dim in 1:3) {
    for (method in c("tetrad", "triangle", "duotrio", "samediff")) {
      fit <- if (method == "samediff") {
        discrim_bayes(method = method, dim = dim, data = c(32, 8, 14, 26))
      } else discrim_bayes(20, 30, method, dim = dim)
      expect_identical(fit$dim, dim)
      expect_identical("dim" %in% names(summary(fit)), dim > 1)
      expect_identical(grepl(sprintf("%d sensory dimensions", dim), interpret(fit)), dim > 1)
      expect_true(hdi(fit)[1L] < fit$mean && fit$mean < hdi(fit)[2L])
    }
    rows <- data.frame(correct = c(17, 19, 18), total = 30)
    history <- prior_from_history(rows, "tetrad", dim = dim, l1_tol = .03)
    expect_identical(history$dim, dim)
    expect_gt(prior_ess(history$prior, dim = dim, n_max = 12), 0)
    expect_equal(prior_conflict(history, 20, 30),
                 prior_conflict(history, 20, 30, dim = dim))
    other_dim <- if (dim == 1L) 2L else 1L
    expect_error(prior_conflict(history, 20, 30, dim = other_dim), "does not match")
    expect_error(discrim_bayes(20, 30, "tetrad", dim = other_dim, dprime_prior = history$prior),
                 "historical prior")
  }
})

test_that("Stan samples an actual dimension-two duo-trio likelihood", {
  skip_if_not_installed("cmdstanr")
  skip_if_not_installed("posterior")
  path <- tryCatch(cmdstanr::cmdstan_path(), error = function(e) "")
  skip_if(!nzchar(path) || !dir.exists(path), "CmdStan is unavailable")
  expect_warning(
    fit <- hierarchical_discrim(c(17, 20, 18, 22, 24, 21), rep(30, 6),
                         method = "duotrio", dim = 2, chains = 2L, parallel_chains = 1L,
                         iter_warmup = 120L, iter_sampling = 80L, seed = 163),
    "MCMC diagnostics"
  )
  expect_identical(fit$dim, 2L)
  expect_true(is.finite(fit$mean) && fit$mean > 0)
  expect_equal(nrow(fit$draws), 160L)
})
