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
  for (dim in list(1, 2, 3, 1L, 2L, 3L)) {
    expect_identical(.validate_dim(dim), as.integer(dim))
  }
  for (dim in list(matrix(2, 1, 1), array(2, dim = 1), 2.5, TRUE, FALSE,
                   0L, 4L, NA, NA_real_, NaN, Inf, "2", c(2, 2), numeric(0))) {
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
  skip_on_cran()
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
    conflict <- prior_conflict(history, 20, 30)
    expect_equal(conflict, prior_conflict(history, 20, 30, dim = dim))
    expect_identical(conflict$method, "tetrad")
    expect_identical(conflict$dim, dim)
    for (result in list(history, conflict)) {
      expect_identical("dim" %in% names(summary(result)), dim > 1)
      expect_identical(any(grepl("squared distances", capture.output(print(result)))), dim > 1)
      expect_identical(grepl("pair centroids", interpret(result)), dim > 1)
    }
    other_dim <- if (dim == 1L) 2L else 1L
    expect_error(prior_conflict(history, 20, 30, dim = other_dim), "does not match")
    expect_error(discrim_bayes(20, 30, "tetrad", dim = other_dim, dprime_prior = history$prior),
                 "historical prior")
  }
})

test_that("Stan samples an actual dimension-two duo-trio likelihood", {
  skip_on_cran()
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


test_that("conditional tau quadrature resolves a sharp different-pair ridge", {
  skip_on_cran()
  # Independent probability-coordinate integral with the inverse chi-square Jacobian.
  fit <- discrim_bayes(method = "samediff", dim = 2, data = c(0, 0, 500000, 500000))
  expected <- c(1.0515604410463, .7593401119115, 0, 2.4876211795197, -14.2830622303674)
  actual <- c(fit$mean, fit$sd, unname(hdi(fit)), fit$log_marginal_likelihood)
  expect_lt(max(abs(actual - expected)), 2e-8)
  expect_match(interpret(fit), "distance < tau", fixed = TRUE)
})

test_that("finite subnormal probabilities and overflowing squares preserve log tails", {
  tails <- .samediff_response_logs(c(.1, 1e200, 1e200, .1), c(54.6, 1e200, .1, 1e200), 2)
  expect_lt(abs(tails[[4L]][1L] - (-743.921559777351)), 1e-10)
  expect_lt(max(abs(exp(tails[[1L]]) + exp(tails[[2L]]) - 1)), 1e-12)
  expect_lt(max(abs(exp(tails[[3L]]) + exp(tails[[4L]]) - 1)), 1e-12)
  expect_lt(abs(tails[[3L]][2L] + log(2)), 1e-12)
  expect_lt(abs(tails[[4L]][2L] + log(2)), 1e-12)
  expect_identical(tails[[3L]][3L], -Inf)
  expect_identical(tails[[4L]][4L], -Inf)
  for (bad in list(TRUE, 1.5, matrix(1, 1, 1))) {
    expect_error(.samediff_response_logs(1, 1, bad), "integer")
    expect_error(.samediff_log_tail(1, bad, 1, FALSE), "integer")
  }
})

test_that("nested and serialized historical priors retain their dimension", {
  skip_on_cran()
  studies <- data.frame(correct = c(17, 19, 18), total = 30)
  history <- prior_from_history(studies, "tetrad", dim = 2, max_components = 1, l1_tol = .5)
  other <- prior_from_history(studies, "tetrad", dim = 3, max_components = 1, l1_tol = .5)
  wrapped <- prior_mixture(list(history$prior, prior_half_normal()), c(1, 1))
  nested <- prior_mixture(list(wrapped, prior_half_normal()), c(1, 1))
  restored <- unserialize(serialize(nested, NULL))
  expect_identical(.history_prior_dim(restored), 2L)
  wire <- jsonlite::fromJSON(jsonlite::toJSON(unclass(nested), auto_unbox = TRUE, force = TRUE))
  expect_identical(wire$from_history, TRUE)
  expect_identical(wire$history_dim, 2L)
  expect_error(prior_mixture(list(restored, other$prior), c(1, 1)), "conflicting history_dim")
  for (mismatched in c(1L, 3L)) {
    expect_error(discrim_bayes(20, 30, "tetrad", dprime_prior = restored, dim = mismatched),
                 "historical prior")
    expect_error(prior_ess(restored, dim = mismatched), "historical prior")
  }
  expect_error(prior_ess(other$prior, reference_prior = history$map_prior, dim = 3),
               "historical prior")
  expect_error(prior_from_history(studies, "tetrad", dim = 3, robust_prior = history$map_prior),
               "historical prior")
  forged <- other
  forged$prior <- nested
  expect_error(prior_conflict(forged, 20, 30), "historical prior")
  forged <- other
  forged$robust_component <- history$map_prior
  expect_error(prior_conflict(forged, 20, 30), "historical prior")
  expect_identical(prior_conflict(history, 20, 30, dim = NULL)$dim, 2L)
  legacy <- prior_from_history(studies, "tetrad", l1_tol = .1)
  legacy$dim <- NULL
  expect_identical(prior_conflict(legacy, 20, 30)$dim, 1L)
})


test_that("conditional tau quadrature resolves non-unanimous boundary peaks", {
  # Independent 70-digit integration in the endpoint-scaled tau coordinate,
  # using log likelihood ss*log1p(-exp(-tau^2/4)) - ds*tau^2/4.
  fit <- discrim_bayes(method = "samediff", dim = 2, data = c(999900, 100, 0, 0))
  expect_warning(
    bounded <- discrim_bayes(method = "samediff", dim = 2, data = c(900000, 100000, 0, 0),
                             tau_bounds = c(1e-6, 1)),
    "tau prior has"
  )
  for (case in list(
    list(fit, 4.999782069375223, 0.00021781488245974534, -1551.7946429781822),
    list(bounded, 0.9999993482657244, 6.517337089696412e-7, -1057761.331398502)
  )) {
    result <- case[[1L]]
    expect_lt(abs(result$tau_summary$mean - case[[2L]]), 2e-11)
    expect_lt(abs(result$tau_summary$sd / case[[3L]] - 1), 2e-7)
    expect_lt(abs(result$mean - 1.1968261597189653), 2e-11)
    expect_lt(abs(result$log_marginal_likelihood - case[[4L]]), 1e-8)
  }
})

test_that("conditional tau variance is centered for a narrow prior", {
  fit <- discrim_bayes(method = "samediff", dim = 2, data = c(1, 0, 0, 0),
                       tau_prior = prior_uniform(2, 2 + 1e-9))
  expect_lt(abs(fit$tau_summary$sd / (1e-9 / sqrt(12)) - 1), 5e-7)
})

test_that("central overflow and far noncentral tails remain accurate in log space", {
  tails <- .samediff_response_logs(c(0, 12.7), c(2e154, 60), 2)
  expect_identical(tails[[1L]][1L], tails[[3L]][1L])
  expect_true(is.finite(tails[[2L]][1L]))
  expect_identical(tails[[2L]][1L], tails[[4L]][1L])
  expect_lt(abs(tails[[2L]][1L] / -1e308 - 1), 1e-15)
  # Independent integral of the radial Bessel density.
  expect_lt(abs(tails[[4L]][2L] - (-562.9752160707046)), 1e-12)
})

test_that("large noncentrality has accurate same-different tails and evidence", {
  skip_on_cran()
  tails <- .samediff_response_logs(c(55, 28.75), c(97, 3), 2)
  # Independent high-precision integration of the radial Bessel density.
  expect_lt(abs(tails[[4L]][1L] - (-445.027184593668)), 1e-12)
  expect_lt(abs(tails[[3L]][2L] - (-170.729544321741)), 1e-12)
  d_bounds <- c(28.75, 28.750001)
  tau_bounds <- c(3, 3.000001)
  fit <- discrim_bayes(method = "samediff", dim = 2, data = c(0, 0, 1, 0),
                       dprime_bounds = d_bounds, tau_bounds = tau_bounds,
                       dprime_prior = prior_uniform(d_bounds[1L], d_bounds[2L]),
                       tau_prior = prior_uniform(tau_bounds[1L], tau_bounds[2L]))
  expect_lt(abs(fit$log_marginal_likelihood - (-170.729544245)), 1e-9)
})

test_that("large scaled Bessel arguments give accurate same-different log tails", {
  tails <- .samediff_response_logs(448, 449, 2)
  # Independent high-precision integral and its complement.
  expect_lt(abs(tails[[3L]] - (-0.27475292251145206)), 1e-12)
  expect_lt(abs(tails[[4L]] - (-1.4261161043265067)), 1e-12)
})

test_that("history components keep provenance and cannot fill other prior roles", {
  skip_on_cran()
  studies <- data.frame(correct = c(17, 19, 18), total = 30)
  history <- prior_from_history(studies, "tetrad", dim = 2, max_components = 1, l1_tol = .5)
  for (method in c("samediff", "anota", "twoac")) {
    expect_error(discrim_bayes(method = method, dim = if (method == "samediff") 3 else 1,
                              tau_prior = history$map_prior),
                 "historical d-prime prior.*tau_prior")
  }
  for (role in c("mu_prior", "sigma_prior")) {
    prior_arg <- setNames(list(history$map_prior), role)
    expect_error(do.call(prior_from_history, c(list(studies, "tetrad", dim = 3), prior_arg)),
                 paste0("historical d-prime prior.*", role))
    expect_error(do.call(hierarchical_discrim,
                         c(list(c(5L, 6L), c(10L, 10L), method = "tetrad", dim = 3), prior_arg)),
                 paste0("historical d-prime prior.*", role))
  }

  multi <- prior_from_history(studies, "tetrad", dim = 2, l1_tol = .03)
  for (prior in list(multi$prior, multi$map_prior)) {
    expect_gt(length(prior$components), 1L)
    for (component in prior$components) {
      expect_identical(component$from_history, TRUE)
      expect_identical(component$history_dim, 2L)
    }
    reweighted <- prior_mixture(prior$components, seq_along(prior$components))
    expect_identical(reweighted$from_history, TRUE)
    expect_identical(reweighted$history_dim, 2L)
    expect_error(discrim_bayes(20, 30, "tetrad", dim = 3, dprime_prior = reweighted),
                 "historical prior")
  }
})


test_that("same-different historical mixtures retain quadrature weights in every dimension", {
  skip_on_cran()
  for (dim in 1:3) {
    history <- prior_from_history(data.frame(correct = c(17, 19, 18), total = 30),
                                  "tetrad", dim = dim, max_components = 1, l1_tol = .5)
    fit_with <- function(prior) {
      expect_warning(
        fit <- discrim_bayes(method = "samediff", data = c(16, 4, 7, 13),
                             dim = dim, dprime_prior = prior),
        "equal perceptual noise"
      )
      fit
    }
    mixture <- fit_with(history$prior)
    components <- lapply(history$prior$components, fit_with)
    joint <- log(history$prior$weights) +
      vapply(components, function(fit) fit$log_marginal_likelihood, numeric(1L))
    evidence <- max(joint) + log(sum(exp(joint - max(joint))))
    weights <- exp(joint - evidence)
    mean <- sum(weights * vapply(components, function(fit) fit$mean, numeric(1L)))
    expect_lt(abs(mixture$log_marginal_likelihood - evidence), 1e-10)
    expect_lt(abs(mixture$mean - mean), 1e-10)
    for (fit in c(list(mixture), components)) {
      expect_lt(abs(sum(fit$d_weights) - diff(range(fit$d_grid))), 1e-12)
      expect_lt(abs(sum(fit$d_weights * fit$d_pdf) - 1), 1e-12)
    }
  }
})
