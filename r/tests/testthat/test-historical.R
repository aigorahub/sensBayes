.cross_family_isopower <- function(reference, target, dprime) {
  warnings <- testthat::capture_warnings(
    value <- isopower_threshold(reference, target, dprime))
  expect_length(warnings, 1L)
  expect_match(warnings, "noise ratio diverges")
  value
}

test_that("mixtures normalize, flatten, and preserve disconnected support", {
  left <- prior_uniform(0, 1)
  right <- prior_uniform(2, 2.1)
  inner <- prior_mixture(list(left, right), c(0.3, 0.7))
  mix <- prior_mixture(list(inner, left), c(0.4, 0.6))
  expect_equal(mix$weights, c(0.12, 0.28, 0.6), tolerance = 1e-15)
  expect_equal(.log_prior_vec(c(-0.1, 1.5, 4), mix), rep(-Inf, 3))
  expect_equal(exp(.log_prior_vec(c(0.4, 2.05), mix)), c(0.72, 2.8))
  expect_equal(.prior_mass_outside(c(0, 1), mix), 0.28)
  expect_equal(.prior_log_mass_inside(mix, 0, 1), log(0.72))
  expect_error(prior_mixture(list(left), 0), "positive")
  expect_error(prior_mixture(rep(list(left), 17), rep(1, 17)), "16")
})

test_that("atomic identity and Bayes linearity hold away from quadrature nodes", {
  left <- prior_uniform(0, 1)
  right <- prior_uniform(2, 4)
  fit <- function(p) discrim_bayes(16, 31, method = "tetrad", dprime_prior = p)
  a <- fit(left)
  b <- fit(right)
  single <- fit(prior_mixture(list(left), 1))
  fields <- c("mean", "sd", "median", "hdi_95", "log_marginal_likelihood")
  expect_equal(a[fields], single[fields], tolerance = 1e-12)
  m <- fit(prior_mixture(list(left, right), c(0.6, 0.4)))
  w <- m$posterior_component_weights
  expect_equal(m$mean, sum(w * c(a$mean, b$mean)), tolerance = 1e-10)
  for (delta in c(0.37231, 1.5, 2.0531, 3.9513)) {
    expected <- sum(w * c(1 - .grid_probability_below(a, delta),
                          1 - .grid_probability_below(b, delta)))
    expect_equal(prob_different(m, delta), expected, tolerance = 1e-10)
  }
  expect_equal(prob_similar(m, 1.2), prob_similar(m, 1.8))
  expect_equal(sum(m$d_weights * m$d_pdf), 1, tolerance = 1e-13)
  expect_warning(clipped <- discrim_bayes(16, 31, method = "tetrad",
                 dprime_prior = m$priors$d_prime, dprime_bounds = c(0, 1)), "outside integration bounds")
  expect_equal(clipped$posterior_component_weights, c(1, 0))
})

test_that("extreme anchors cancel before weighting across normal families", {
  a <- prior_normal(-1e20, 1e10)
  b <- prior_normal(1e20, 1e10)
  aa <- .prior_density_parts(8, a, c(0, 8))
  bb <- .prior_density_parts(8, b, c(0, 8))
  expect_equal(aa$z, bb$z)
  expect_equal(bb$log_density - aa$log_density, 16, tolerance = 1e-12)
  for (p in list(prior_mixture(list(b, b), c(0.2, 0.8)),
                 prior_mixture(list(b, prior_truncated_normal(1e20, 1e10)), c(0.5, 0.5)))) {
    expect_warning(fit <- discrim_bayes(5, 10, dprime_prior = p), "outside integration bounds")
    expect_equal(fit$posterior_component_weights, p$weights, tolerance = 1e-12)
  }
})

test_that("two-dimensional mixtures publish each marginal and joint weights", {
  d <- prior_mixture(list(prior_uniform(0, 2), prior_uniform(2, 4)), c(0.25, 0.75))
  tau <- prior_mixture(list(prior_uniform(0.1, 1), prior_uniform(1, 3)), c(0.6, 0.4))
  counts <- list(anota = c(4, 2, 1, 4), samediff = c(4, 2, 3, 5), twoac = c(3, 1, 6))
  fit_2d <- function(method) {
    if (method == "anota") {
      return(discrim_bayes(method = method, hits = 4, n_a = 6, false_alarms = 1, n_not_a = 5,
                           dprime_prior = d, tau_prior = tau))
    }
    discrim_bayes(data = counts[[method]], method = method, dprime_prior = d, tau_prior = tau)
  }
  for (method in names(counts)) {
    fit <- fit_2d(method)
    w <- fit$joint_posterior_component_weights
    expect_equal(dim(w), c(2L, 2L))
    expect_equal(sum(w), 1, tolerance = 1e-13)
    expect_equal(rowSums(w), fit$posterior_component_weights)
    expect_equal(colSums(w), fit$tau_posterior_component_weights)
    expect_true(is.finite(fit$log_marginal_likelihood))
  }
  tau_only <- discrim_bayes(data = counts$twoac, method = "twoac", tau_prior = tau)
  expect_null(tau_only$posterior_component_weights)
  expect_null(tau_only$joint_posterior_component_weights)
  expect_equal(sum(tau_only$tau_posterior_component_weights), 1)
  expect_error(hierarchical_discrim(c(5, 5), c(8, 8), mu_prior = d), "Tier 1")
})

test_that("full-count marginal likelihoods sum to one", {
  p <- prior_uniform(0, 8)
  mass <- vapply(0:5, function(k) exp(discrim_bayes(k, 5, dprime_prior = p)$log_marginal_likelihood), numeric(1))
  expect_equal(sum(mass), 1, tolerance = 1e-12)
  joint <- outer(0:2, 0:2, Vectorize(function(j, k) {
    exp(discrim_bayes(hits = j, n_a = 2, false_alarms = k, n_not_a = 2, method = "anota",
        dprime_prior = p, tau_prior = prior_uniform(0, 3))$log_marginal_likelihood)
  }))
  expect_equal(sum(joint), 1, tolerance = 1e-10)
})

test_that("shortest contiguous intervals handle plateaus and secondary modes", {
  expect_equal(.hdi_from_grid(c(0, 1, 2, 2.1, 5, 6), c(0.25, 0.25, 5, 5, 0.25, 0.25),
                              c(0, 0.25, 0.25, 0.75, 0.75, 1), 0.5), c(2, 2.1), tolerance = 1e-9)
  x <- seq(0, 8, length.out = 4097)
  for (fixture in list(list(w = 0.45, m = 0.4, s = 0.15, sd = 0.35, oracle = c(2.40828243, 3.59171757)),
                       list(w = 0.3, m = 0, s = 0.1, sd = 0.25, oracle = c(2.7331084, 3.2668916)))) {
    mass <- function(m, s) stats::pnorm(8, m, s) - stats::pnorm(0, m, s)
    cdf <- function(x) {
      fixture$w * (stats::pnorm(x, fixture$m, fixture$s) - stats::pnorm(0, fixture$m, fixture$s)) /
        mass(fixture$m, fixture$s) + (1 - fixture$w) *
        (stats::pnorm(x, 3, fixture$sd) - stats::pnorm(0, 3, fixture$sd)) / mass(3, fixture$sd)
    }
    pdf <- fixture$w * stats::dnorm(x, fixture$m, fixture$s) / mass(fixture$m, fixture$s) +
      (1 - fixture$w) * stats::dnorm(x, 3, fixture$sd) / mass(3, fixture$sd)
    hdi <- .hdi_from_grid(x, pdf, cdf(x), 0.5)
    expect_equal(diff(cdf(hdi)), 0.5, tolerance = 1e-8)
    expect_equal(hdi, fixture$oracle, tolerance = 5e-5)
  }
})

test_that("historical MAP, conflict, and prior size agree with Python", {
  skip_on_cran()
  studies <- data.frame(
    correct = c(11, 10, 20, 16, 18, 17, 14, 18, 17, 7, 5, 21, 12, 15, 20, 15, 10, 17, 10, 9, 15, 15, 13, 15, 14),
    total = c(29, 26, 27, 30, 26, 34, 26, 35, 32, 25, 26, 35, 30, 34, 31, 29, 26, 29, 26, 25, 33, 29, 32, 30, 35)
  )
  expect_warning(h <- prior_from_history(studies, "tetrad"), "l1_error")
  expect_s3_class(h, "sensbayes_historical_prior")
  expect_true(h$max_mass_error < 1e-6)
  expect_equal(sum(h$d_weights * h$map_pdf_exact), 1, tolerance = 1e-12)
  expect_equal(h$map_summary$mean, 0.8809677043632074, tolerance = 1e-6)
  expect_equal(h$map_summary$sd, 0.411504183968589, tolerance = 1e-6)
  expect_lt(abs(h$l1_error - 0.01508682531798752), 1e-8)
  expect_equal(prior_ess(h$prior), structure(5.640661552205339, capped = FALSE, non_monotone = FALSE), tolerance = 1e-4)
  conflict <- prior_conflict(h, 16, 31)
  expect_identical(conflict$level, "none")
  expect_equal(conflict$bf_conflict, 0.5754728902437553, tolerance = 1e-6)
  expect_equal(conflict$p_predictive, 0.7905070162308915, tolerance = 1e-8)
  expected <- utils::tail(discrim_bayes(16, 31, method = "tetrad",
                          dprime_prior = h$prior)$posterior_component_weights, 1)
  expect_equal(conflict$posterior_robust_weight, expected, tolerance = 1e-10)
  mild <- prior_conflict(h, 24, 31)
  expect_equal(mild$bf_conflict, 3.2742297043, tolerance = 1e-6)
  expect_gt(mild$p_predictive, 0.05)
  expect_identical(mild$level, "mild")
  expect_identical(prior_conflict(h, 27, 31)$level, "mild")
  expect_identical(prior_conflict(h, 28, 31)$level, "strong")
  conflict_rows <- data.frame(
    correct = c(21, 22, 25, 21, 22, 26, 23, 21, 24, 25, 16, 21, 29, 19, 27, 20, 22, 25, 20, 24),
    total = c(27, 27, 29, 27, 31, 35, 31, 29, 27, 29, 25, 29, 33, 26, 32, 27, 29, 28, 31, 30)
  )
  conflict_history <- prior_from_history(conflict_rows, "tetrad")
  far <- prior_conflict(conflict_history, 16, 31)
  expect_equal(far$bf_conflict, 14.7537333891, tolerance = 1e-6)
  expect_gt(far$p_predictive, 0.01)
  expect_identical(far$level, "strong")
  expect_error(prior_from_history(transform(studies, protocol = "hexad"), "tetrad"), "must agree")
  mixed_warnings <- testthat::capture_warnings(
    mixed <- prior_from_history(data.frame(correct = c(8, 10, 15), total = 20,
      protocol = c("hexad", "tetrad", "2-AFC")), robust_weight = 0, l1_tol = 0.5))
  expect_length(mixed_warnings, 1L)
  expect_match(mixed_warnings, "mixes unspecified")
  expect_identical(mixed$prior, mixed$map_prior)
  expect_equal(mixed$studies$protocol, c("hexad", "tetrad", "twoafc"))
  expect_error(prior_conflict(mixed, 16, 31), "explicitly")
  expect_warning(check <- prior_conflict(mixed, 16, 31, "hexad"), "equal perceptual noise")
  expect_equal(check$posterior_robust_weight, 0)
})

test_that("window conditioning and sequential first crossing remain stable", {
  history <- structure(list(
    studies = data.frame(protocol = "tetrad"), map_prior = prior_uniform(0, 1e20),
    robust_component = prior_uniform(0, 8), robust_weight = 0.2
  ), class = "sensbayes_historical_prior")
  conflict <- prior_conflict(history, 16, 31)
  expect_equal(conflict$bf_conflict, 1, tolerance = 1e-12)
  expect_equal(conflict$posterior_robust_weight, 1, tolerance = 1e-12)
  expect_equal(.prior_log_mass_inside(history$map_prior, 0, 8), log(8 / 1e20))
  expect_equal(prior_ess(prior_uniform(0.500001, 0.500002), n_max = 4),
               structure(4, capped = TRUE, non_monotone = FALSE))
  mix <- function(means, w) prior_mixture(lapply(means, prior_truncated_normal, scale = 0.001), w)
  expect_equal(prior_ess(mix(c(1, 2.75), c(0.7, 0.3)), "twoafc",
                         mix(c(0.25, 4), c(0.15, 0.85)), 4),
               structure(2.495522, capped = FALSE, non_monotone = FALSE), tolerance = 1e-5)
})

test_that("bounded moments, constrained EM, and extreme counts are resolved", {
  for (fixture in list(list(x = c(0.001, 0.002, 0.03, 0.12), p = c(0.70, 0.15, 0.10, 0.05)),
                       list(x = c(0.009, 0.01, 0.011), p = c(0.2, 0.6, 0.2)))) {
    fit <- .history_em_fit(fixture$x, fixture$p, c(-5, 0), c(0.003, 0.1))
    expect_true(all(diff(fit$progress) >= -1e-13))
    for (component in fit$prior$components) {
      expect_true(component$scale >= 0.02)
      expect_true(-component$loc / component$scale <= 20 + 1e-12)
    }
  }
  extreme <- data.frame(correct = c(2147483647, 2147483647, 2147483647),
                        total = 2147483647, protocol = "twoafc")
  fit <- .history_hyperposterior(extreme, prior_truncated_normal(0, 2, -4, 8),
                                prior_truncated_normal(0, 1, 0.02, 4))
  expect_true(fit$error < 1e-6)
  expect_equal(sum(fit$w * fit$density), 1, tolerance = 1e-12)
})

historical_convergence_samples <- function() {
  list(
    consistent = data.frame(
      correct = c(11, 10, 20, 16, 18, 17, 14, 18, 17, 7, 5, 21, 12, 15, 20, 15, 10, 17, 10, 9, 15, 15, 13, 15, 14),
      total = c(29, 26, 27, 30, 26, 34, 26, 35, 32, 25, 26, 35, 30, 34, 31, 29, 26, 29, 26, 25, 33, 29, 32, 30, 35),
      protocol = "tetrad"),
    conflict = data.frame(
      correct = c(21, 22, 25, 21, 22, 26, 23, 21, 24, 25, 16, 21, 29, 19, 27, 20, 22, 25, 20, 24),
      total = c(27, 27, 29, 27, 31, 35, 31, 29, 27, 29, 25, 29, 33, 26, 32, 27, 29, 28, 31, 30),
      protocol = "tetrad"),
    pooled = data.frame(correct = rep(80, 500), total = 100, protocol = "twoafc"),
    one_study = data.frame(correct = 800, total = 1000, protocol = "twoafc"),
    two_studies = data.frame(correct = rep(800, 2), total = 1000, protocol = "twoafc")
  )
}

test_that("historical panels converge for broad, concentrated, and sparse histories", {
  skip_on_cran()
  mu <- prior_truncated_normal(0, 2, -4, 8)
  sigma <- prior_truncated_normal(0, 1, .02, 4)
  for (rows in historical_convergence_samples()) {
    standard <- .history_hyperposterior(rows, mu, sigma, 10L, 32L)
    doubled <- .history_hyperposterior(rows, mu, sigma, 20L, 64L)
    expect_lte(length(standard$mu), 16000L)
    expect_lt(max(standard$error, doubled$error), 1e-6)
    a <- .history_map_summary(standard)
    b <- .history_map_summary(doubled)
    expect_lt(max(abs(unlist(a[1:3]) - unlist(b[1:3]))), 1e-4)
  }
})

test_that("concentrated distinct studies and INT32 boundary resolve", {
  skip_on_cran()
  mu <- prior_truncated_normal(0, 2, -4, 8)
  sigma <- prior_truncated_normal(0, 1, .02, 4)
  sharp <- data.frame(correct = 700000:700499, total = 1e6, protocol = "twoafc")
  expect_lt(length(.history_study_edges(sharp)$edges), 400)
  fit <- .history_hyperposterior(sharp, mu, sigma)
  expect_lt(fit$error, 1e-6)
  expect_equal(sum(fit$w * fit$density), 1, tolerance = 1e-12)
  boundary <- data.frame(correct = 0, total = 2147483647, protocol = "twoafc")
  # The log likelihood has derivative -n / sqrt(pi) at d-prime zero.
  first_drop <- .history_study_edges(boundary)$edges[2L]
  expect_lt(abs(first_drop - sqrt(pi) / boundary$total), 1e-15)
  fit <- .history_hyperposterior(boundary, mu, sigma)
  expect_lt(fit$error, 1e-6)
  expect_equal(sum(fit$w * fit$density), 1, tolerance = 1e-12)
})

test_that("normalized K=1 compression agrees with Python", {
  skip_on_cran()
  rows <- historical_convergence_samples()$conflict
  fit <- prior_from_history(rows, max_components = 1L, l1_tol = 1)
  expect_identical(fit$map_prior$family, "truncated_normal")
  expect_equal(fit$l1_error, 0.24733262892680874, tolerance = 1e-6)
})

test_that("mixture endpoints are independent and narrow components retain their mass", {
  mix <- prior_mixture(list(prior_uniform(0, 1), prior_uniform(2, 3)), c(.5, .5))
  expect_equal(.log_prior_vec(c(1, 2), mix), rep(log(.5), 2L))
  expect_equal(.log_prior_vec(c(1, 2), mix),
               vapply(c(1, 2), .log_prior_vec, numeric(1L), prior = mix))
  wide <- prior_uniform(0, 8)
  mix <- prior_mixture(list(prior_half_normal(1e-9), wide), c(.5, .5))
  fit <- discrim_bayes(1, 1, "twoafc", dprime_prior = mix)
  marginal_wide <- exp(discrim_bayes(1, 1, "twoafc", dprime_prior = wide)$log_marginal_likelihood)
  expect_equal(fit$posterior_component_weights, c(.5, marginal_wide) / (.5 + marginal_wide),
               tolerance = 1e-8)
  tiny <- prior_mixture(list(prior_uniform(1000, 1000 + 2e-12), prior_uniform(1002, 1004)), c(.2, .8))
  expect_error(discrim_bayes(1, 1, "twoafc", dprime_prior = tiny, dprime_bounds = c(1000, 1008)),
               "unresolved positive-width component")
  empty <- prior_mixture(list(prior_uniform(992, 1000), prior_uniform(1002, 1004)), c(.2, .8))
  expect_warning(fit <- discrim_bayes(1, 1, "twoafc", dprime_prior = empty,
    dprime_bounds = c(1000, 1008)), "outside integration bounds")
  expect_equal(fit$posterior_component_weights, c(0, 1))
  bad <- prior_mixture(list(prior_normal(1e50, 1), wide), c(.5, .5))
  expect_error(discrim_bayes(1, 1, "twoafc", dprime_prior = bad), "zero probability mass")
})

test_that("zero-weight collapsed components leave the uniform posterior intact", {
  lo <- 1e10
  prior <- prior_mixture(list(prior_half_normal(), prior_uniform(lo, lo + 8)), c(.2, .8))
  expect_warning(fit <- discrim_bayes(1, 1, "twoafc", dprime_prior = prior,
    dprime_bounds = c(lo, lo + 8)), "outside integration bounds")
  expect_equal(fit$posterior_component_weights, c(0, 1))
  expect_identical(fit$mean, lo + 4)
  expect_equal(prob_different(fit, lo + 4), .5, tolerance = 1e-6)
})

test_that("2D quadrature retains narrow d-prime and tau component evidence", {
  d <- prior_mixture(list(prior_half_normal(1e-11), prior_uniform(0, 8)), c(.5, .5))
  lo <- 1e-6
  hi <- 5
  center <- .2
  tau <- prior_mixture(list(prior_truncated_normal(center, 1e-11, lo, hi),
                            prior_uniform(lo, hi)), c(.5, .5))
  fit <- discrim_bayes(method = "samediff", data = c(1, 0, 0, 0), dprime_prior = d, tau_prior = tau)
  likelihood <- function(t) 2 * stats::pnorm(t / sqrt(2)) - 1
  oracle <- c(likelihood(center), stats::integrate(likelihood, lo, hi)$value / (hi - lo))
  expect_equal(fit$posterior_component_weights, c(.5, .5), tolerance = 1e-9)
  expect_equal(fit$tau_posterior_component_weights, oracle / sum(oracle), tolerance = 2e-6)
})

test_that("large positive lower bounds preserve all four component ratios", {
  half <- prior_half_normal()
  normal <- prior_normal(0, 1.5)
  trunc <- prior_truncated_normal(0, 1.5)
  cases <- list(list(half, half), list(normal, normal), list(trunc, half), list(half, normal))
  for (k in 0:1) {
    for (i in seq_along(cases)) {
      prior <- prior_mixture(cases[[i]], c(.2, .8))
      expect_warning(fit <- discrim_bayes(k, 1, "twoafc", dprime_prior = prior,
        dprime_bounds = c(1e10, 1e10 + 8)), "outside integration bounds")
      expect_equal(fit$posterior_component_weights,
                   if (i == 4L) c(1 / 3, 2 / 3) else c(.2, .8), tolerance = 1e-12)
      expect_gte(fit$mean, 1e10)
      expect_lte(fit$mean, 1e10 + 8)
    }
  }
})

test_that("conditional conflict resolves both the high-count likelihood and prior", {
  prior <- prior_truncated_normal(1, .02)
  k <- 990000
  n <- 1000000
  fit <- discrim_bayes(k, n, "twoafc", dprime_prior = prior)
  grid <- .history_conflict_quadrature(fit, prior, k, n, "twoafc")
  expect_equal(sum(exp(grid$log_w)), 1, tolerance = 1e-12)
  expect_equal(sum(grid$d * exp(grid$log_w)), 1, tolerance = 1e-12)
  custom <- list(map_prior = prior, robust_component = prior_half_normal(), robust_weight = .2)
  conflict <- prior_conflict(custom, k, n, "twoafc")
  expect_identical(conflict$level, "strong")
  expect_lt(conflict$p_predictive, 1e-20)
  expect_gt(conflict$log_bf_conflict, 700)
  probabilities <- vapply(0:11, function(j) {
    f <- discrim_bayes(j, 11, "twoafc", dprime_prior = prior)
    exp(.history_conditional_evidence(f, prior, j, 11, "twoafc")$log_z)
  }, numeric(1))
  expect_equal(sum(probabilities), 1, tolerance = 1e-12)
})

test_that("hyperposterior intervals use the marginal panel CDF", {
  expect_warning(fit <- prior_from_history(data.frame(correct = 1, total = 1), "twoafc",
    mu_prior = prior_uniform(6, 8), sigma_prior = prior_uniform(.02, .03),
    l1_tol = 2), "fewer than three")
  expect_lt(max(abs(fit$hyper_summary$mu$ci_95 - c(6.05, 7.95))), 1e-3)
  expect_lt(max(abs(fit$hyper_summary$sigma$ci_95 - c(.02025, .02975))), 2e-6)
})

test_that("HDI widths agree with independent dense quantiles on random mixtures", {
  set.seed(197)
  x <- seq(-8, 8, length.out = 6001L)
  dense <- seq(-8, 8, length.out = 100001L)
  for (i in seq_len(6L)) {
    w <- stats::rexp(3)
    w <- w / sum(w)
    means <- stats::runif(3, -3, 3)
    scales <- stats::runif(3, .15, 1)
    mixture <- function(x, normal) {
      as.vector(vapply(seq_along(w), function(j) normal(x, means[j], scales[j]),
                       numeric(length(x))) %*% w)
    }
    pdf <- mixture(x, stats::dnorm)
    cdf <- mixture(x, stats::pnorm)
    ref <- mixture(dense, stats::pnorm)
    for (prob in c(.5, .8, .95)) {
      starts <- seq(0, 1 - prob, length.out = 35001L)
      inv <- function(p) stats::approx(ref, dense, p, rule = 2L, ties = "ordered")$y
      oracle <- min(inv(starts + prob) - inv(starts))
      expect_lt(abs(diff(.hdi_from_grid(x, pdf, cdf, prob)) - oracle), 2e-5)
    }
  }
})


test_that("protocol_id is metadata and never a partially matched protocol column", {
  rows <- data.frame(correct = c(17, 19, 18), total = 30, protocol_id = "triangle")
  expect_error(prior_from_history(rows), "Supply a protocol")
  fit <- prior_from_history(rows, "tetrad", max_components = 1L, l1_tol = .5)
  expect_identical(fit$studies$protocol, rep("tetrad", 3L))
})

.calibration_sauces <- data.frame(
  ref_correct = c(59, 37, 50, 58, 54, 79), ref_total = c(124, 100, 104, 128, 124, 132),
  target_correct = c(65, 38, 59, 78, 57, 92), target_total = c(124, 96, 108, 124, 120, 132)
)
.calibration_spicy <- data.frame(
  ref_correct = c(50, 62), ref_total = c(124, 132),
  target_correct = c(51, 59), target_total = c(128, 132)
)

test_that("paired protocol calibration agrees with Ennis examples and swaps exactly", {
  skip_on_cran()
  forward <- compare_protocols(.calibration_sauces)
  swapped <- .calibration_sauces[c(3L, 4L, 1L, 2L)]
  names(swapped) <- names(.calibration_sauces)
  reverse <- compare_protocols(swapped, "tetrad", "triangle")
  expect_lt(abs(forward$mean - 1.0868), .002)
  expect_lt(abs(prob_target_more_powerful(forward) - .9991), .002)
  expect_lt(abs(forward$effect_ratio_mean - reverse$mean), 1e-12)
  expect_lt(abs(forward$effect_ratio_sd - reverse$sd), 1e-12)
  expect_lt(abs(forward$effect_ratio_median - reverse$median), 1e-12)
  expect_lt(max(abs(effect_ratio_hdi(forward) - hdi(reverse))), 1e-12)
  expect_lt(abs(forward$log_marginal_likelihood - reverse$log_marginal_likelihood), 1e-12)
  spicy <- compare_protocols(.calibration_spicy)
  expect_lt(abs(spicy$mean - 1.4566), .002)
  expect_lt(abs(prob_target_more_powerful(spicy) - .5049), .002)
  expect_equal(prob_noise_below(spicy, 1) + prob_noise_above(spicy, 1), 1, tolerance = 1e-13)
  expect_match(interpret(spicy), "estimated noise")
  expect_match(paste(capture.output(print(spicy)), collapse = " "), "estimated noise")
})

test_that("calibration resolves concentrated likelihood and prior windows", {
  skip_on_cran()
  n <- 2147483647
  large <- compare_protocols(data.frame(ref_correct = 897748398, ref_total = n,
                                       target_correct = 1060445523, target_total = n))
  expect_lt(abs(large$mean - 1), 1e-7)
  expect_true(large$sd > 7.7e-5 && large$sd < 8e-5)
  expect_true(is.finite(large$log_marginal_likelihood))
  small <- compare_protocols(.calibration_sauces[1L, ],
                             dprime_prior = prior_uniform(1, 1 + 1e-8))
  expect_true(is.finite(small$log_marginal_likelihood))
  expect_error(compare_protocols(.calibration_spicy, ratio_bounds = c(1e-320, 1e-319)),
               "representable")
  expect_equal(isopower_threshold("triangle", "tetrad"), 1.4238620452, tolerance = 1e-10)
  expect_equal(isopower_threshold("triangle", "tetrad", 1e-8), sqrt(2), tolerance = 1e-13)
  expect_equal(.cross_family_isopower("triangle", "threeafc", 1e-8), sqrt(3 * pi) / 1e-8,
               tolerance = 1e-13)
  expect_null(isopower_threshold("triangle", "hexad"))
  expect_null(asymptotic_isopower_limit("triangle", "twoafc"))
  expect_equal(asymptotic_isopower_limit("triangle", "hexad"), 1.722441150, tolerance = 1e-8)
  expect_equal(asymptotic_isopower_limit("tetrad", "hexad"), 1.217949817, tolerance = 1e-8)
  expect_error(isopower_threshold("tetrad", "triangle", 8), "exceeds")
})

test_that("protocol provenance is serialized and warnings are counted once", {
  skip_on_cran()
  rows <- data.frame(correct = 16:18, total = 31L)
  archive <- prior_from_history(rows, "triangle", max_components = 1L, l1_tol = .5)
  atomic <- archive$map_prior
  mix <- prior_mixture(rep(list(atomic), 4), rep(1, 4))
  for (prior in list(atomic, mix)) {
    for (expr in list(
      quote(discrim_bayes(12, 24, method = "tetrad", dprime_prior = prior)),
      quote(discrim_bayes(method = "samediff", data = c(8, 2, 5, 10), dprime_prior = prior)),
      quote(prior_ess(prior, "tetrad", reference_prior = prior, n_max = 3)),
      quote(prior_conflict(archive, 12, 24, "tetrad"))
    )) {
      caught <- testthat::capture_warnings(eval(expr))
      caught <- grep("equal perceptual noise", caught, value = TRUE)
      expect_length(caught, 1L)
      if (grepl("samediff", caught)) expect_false(grepl("target_method", caught))
    }
    expect_no_warning(discrim_bayes(13, 24, dprime_prior = prior))
  }
  fixed <- prior_from_history(rows, "triangle", l1_tol = .1, target_method = "tetrad",
                              protocol_noise = c(triangle = 1, tetrad = 1.2))
  rescaled <- prior_from_history(rows, "triangle", l1_tol = .1, target_method = "tetrad",
                                 protocol_noise = c(triangle = 5, tetrad = 6))
  expect_identical(fixed$map_summary, rescaled$map_summary)
  expect_lt(fixed$map_summary$mean, archive$map_summary$mean)
  expect_equal(fixed$protocol_noise, c(tetrad = 1, triangle = 1 / 1.2))
  expect_identical(fixed$source_protocols, c(triangle = 3L))
  expect_identical(prior_conflict(fixed, 15, 31)$method, "tetrad")
  expect_match(interpret(fixed), "prior effective size")
  expect_identical(unserialize(serialize(fixed$map_prior, NULL)), fixed$map_prior)
  expect_identical(fixed$map_prior$history_target_method, attr(fixed$map_prior, "history_target_method"))
  expect_error(discrim_bayes(13, 24, dprime_prior = fixed$prior), "target_method")
  expect_error(prior_from_history(rows, "triangle", target_method = "tetrad",
                 protocol_noise = c(triangle = 1e308, tetrad = 1e-308)), "unrepresentable")
  equal <- prior_from_history(rows, "triangle", l1_tol = .1, protocol_noise = "equal")
  expect_no_warning(discrim_bayes(13, 24, method = "tetrad", dprime_prior = equal$prior))
})

test_that("historical transfer normalizes each uncertain predictive density", {
  skip_on_cran()
  calibration <- compare_protocols(.calibration_sauces)
  rows <- data.frame(correct = rep(25L, 10L), total = 30L)
  uncertain <- prior_from_history(rows, "triangle", protocol_noise = calibration, l1_tol = .1)
  fixed <- prior_from_history(rows, "triangle", target_method = "tetrad", l1_tol = .1,
                              protocol_noise = c(triangle = 1, tetrad = calibration$median))
  expect_true(uncertain$noise_uncertainty)
  expect_equal(uncertain$protocol_noise, c(tetrad = 1, triangle = 1 / calibration$median))
  expect_lt(abs(sum(uncertain$d_weights * uncertain$map_pdf_exact) - 1), 1e-12)
  expect_gt(uncertain$map_summary$sd, fixed$map_summary$sd)
  sizes <- lapply(list(uncertain$map_prior, fixed$map_prior), function(prior) {
    caught <- testthat::capture_warnings(size <- prior_ess(prior))
    non_monotone <- attr(size, "non_monotone")
    expect_length(caught, as.integer(non_monotone))
    if (non_monotone) expect_match(caught, "reference posterior variance rose")
    as.numeric(size)
  })
  expect_lte(sizes[[1L]], sizes[[2L]])
})

test_that("calibration handles extreme priors, boundary peaks, gaps, isopower switch and robust_prior target", {
  skip_on_cran()
  probe <- data.frame(ref_correct = 59L, ref_total = 124L, target_correct = 65L, target_total = 124L)
  shifted <- compare_protocols(probe, dprime_prior = prior_truncated_normal(1e20, 1e10))
  expect_equal(shifted$log_marginal_likelihood, -14.03347288, tolerance = 1e-6)

  boundary <- compare_protocols(
    data.frame(ref_correct = 1000000L, ref_total = 1000000L, target_correct = 1000000L, target_total = 1000000L),
    dprime_prior = prior_uniform(0, 0.4),
    log_ratio_prior = prior_uniform(-0.5, 0.5)
  )
  expect_equal(boundary$log_marginal_likelihood, -2039820.49854, tolerance = 1e-4)

  partial <- expect_no_warning(compare_protocols(probe, log_ratio_prior = prior_uniform(-1, 0)))
  expect_true(is.finite(partial$log_marginal_likelihood))
  expect_lte(hdi(partial)[2L], 1 + 1e-12)

  gapped <- expect_no_warning(compare_protocols(
    probe,
    log_ratio_prior = prior_mixture(list(prior_uniform(-1, -0.5), prior_uniform(0.5, 1)), c(0.5, 0.5))
  ))
  expect_true(is.finite(gapped$log_marginal_likelihood))
  expect_error(compare_protocols(probe, ratio_bounds = c(1, 1 + .Machine$double.eps)), "unresolved")

  expect_equal(.cross_family_isopower("tetrad", "threeafc", 1e-4), 15349.900657, tolerance = 1e-7)
  r_below <- .cross_family_isopower("tetrad", "threeafc", 9.99e-4)
  r_at <- .cross_family_isopower("tetrad", "threeafc", 1e-3)
  r_above <- .cross_family_isopower("tetrad", "threeafc", 1.001e-3)
  expect_gt(r_below, r_at)
  expect_gt(r_at, r_above)
  expect_lt(abs((r_above - r_at) / r_at + 0.001), 1e-5)

  for (proto in c("twoafc", "triangle")) {
    expect_error(
      prior_from_history(
        data.frame(correct = c(1L, 1L, 1L), total = c(4L, 4L, 4L)),
        proto,
        target_method = "tetrad",
        protocol_noise = stats::setNames(c(1e160, 1), c("tetrad", proto))
      ),
      "unresolved"
    )
  }

  tet_atomic <- prior_from_history(
    data.frame(correct = c(16L, 17L, 18L), total = c(30L, 30L, 30L)),
    "triangle",
    target_method = "tetrad",
    protocol_noise = c(triangle = 1, tetrad = 1.2),
    max_components = 1L,
    l1_tol = 0.5
  )
  expect_false(identical(tet_atomic$map_prior$family, "mixture"))
  expect_error(
    prior_from_history(
      data.frame(correct = c(16L, 17L, 18L), total = c(30L, 30L, 30L)),
      "triangle",
      robust_prior = tet_atomic$map_prior,
      l1_tol = 0.5
    ),
    "target_method"
  )

  narrow_lp <- prior_mixture(list(prior_uniform(-1, 1), prior_uniform(0, 1e-13)), c(0.5, 0.5))
  narrow_fit <- compare_protocols(probe, log_ratio_prior = narrow_lp)
  rule <- sensBayes:::.calibration_rule(narrow_fit)
  expect_equal(sum(rule$w * exp(rule$x)), narrow_fit$mean, tolerance = 1e-6)

  for (bad_lp in list(
    prior_mixture(list(prior_uniform(-1, 1), prior_uniform(0, 1e-16)), c(0.5, 0.5)),
    prior_normal(0, 1e-17),
    prior_mixture(list(prior_uniform(-1, 1), prior_normal(0, 1e-17)), c(0.5, 0.5))
  )) {
    expect_error(compare_protocols(probe, log_ratio_prior = bad_lp), "unresolved")
  }
  for (bad_dp in list(
    prior_mixture(list(prior_uniform(0, 3), prior_uniform(1, 1 + 1e-15)), c(0.5, 0.5)),
    prior_mixture(list(prior_uniform(0, 3), prior_truncated_normal(1, 1e-17, lower = 0)), c(0.5, 0.5)),
    prior_half_normal(1e-17)
  )) {
    expect_error(compare_protocols(probe, dprime_prior = bad_dp), "unresolved")
  }
})

test_that("isopower thresholds and Pitman limits handle extreme small effects cleanly", {
  expect_equal(isopower_threshold("triangle", "tetrad"), 1.4238620452, tolerance = 1e-10)
  expect_equal(isopower_threshold("triangle", "tetrad", 1e-180), sqrt(2), tolerance = 1e-14)
  expect_equal(.cross_family_isopower("tetrad", "threeafc", 1e-180), (sqrt(3 * pi) / 2) / 1e-180, tolerance = 1e-14)
  expect_equal(.cross_family_isopower("tetrad", "threeafc", 1e-4), 15349.900657, tolerance = 1e-7)
  for (center in c(1e-3, 2e-3, 5e-3)) {
    v_lo <- .cross_family_isopower("tetrad", "threeafc", center - 1e-11)
    v_mid <- .cross_family_isopower("tetrad", "threeafc", center)
    v_hi <- .cross_family_isopower("tetrad", "threeafc", center + 1e-11)
    expect_gt(v_lo, v_mid)
    expect_gt(v_mid, v_hi)
  }
  expect_equal(asymptotic_isopower_limit("triangle", "hexad"), 1.722441150, tolerance = 1e-8)
  expect_equal(asymptotic_isopower_limit("tetrad", "hexad"), 1.217949817, tolerance = 1e-8)
  expect_null(isopower_threshold("triangle", "hexad"))
  expect_null(asymptotic_isopower_limit("triangle", "twoafc"))
})

test_that("cross-family calibration and historical targets warn once", {
  skip_on_cran()
  pair <- data.frame(ref_correct = 16L, ref_total = 31L,
                     target_correct = 22L, target_total = 31L)
  caught <- testthat::capture_warnings(fit <- compare_protocols(pair, "Triangle", "3-AFC"))
  expect_length(caught, 1L)
  expect_match(caught, "mixes unspecified")
  expect_identical(fit$target, "threeafc")

  expect_no_warning(message <- interpret(fit))
  expect_match(message, "higher power")
  expect_no_warning(printed <- capture.output(print(fit)))
  expect_identical(printed, message)
  rows <- data.frame(correct = 16:18, total = 31)
  caught <- testthat::capture_warnings(h <- prior_from_history(
    rows, "triangle", target_method = "threeafc", protocol_noise = "equal", l1_tol = 0.1))
  expect_length(caught, 1L)
  expect_match(caught, "mixes unspecified")
  expect_identical(h$target_method, "threeafc")
  expect_null(.cross_family_isopower("triangle", "twoafc", 1))
  same <- prior_from_history(rows, "threeafc", protocol_noise = fit, l1_tol = 0.1)
  equal <- prior_from_history(rows, "threeafc", protocol_noise = "equal", l1_tol = 0.1)
  expect_true(same$noise_calibrated)
  expect_false(same$noise_uncertainty)
  expect_identical(same$map_summary, equal$map_summary)
})

test_that("prior ESS records rises in expected reference posterior variance", {
  prior <- prior_truncated_normal(4, 0.6, 0, 8)
  expect_warning(found <- prior_ess(prior, "triangle", n_max = 30),
                 "reference posterior variance rose")
  expect_equal(found, structure(24.756793676, capped = FALSE, non_monotone = TRUE),
               tolerance = 1e-8)
  expect_warning(capped <- prior_ess(prior, "triangle", n_max = 10),
                 "reference posterior variance rose")
  expect_identical(capped, structure(10, capped = TRUE, non_monotone = TRUE))
  expect_false(attr(prior_ess(prior_half_normal()), "non_monotone"))
})

test_that("fourth-order gains splice smoothly to the multidimensional surrogates", {
  coefficients <- list(
    triangle = c(-(1 - 1 / pi) / (96 * sqrt(3)), -1 / (72 * pi * sqrt(3))),
    tetrad = c(-11 / 864, -67 / (1620 * pi * sqrt(3))),
    duotrio = c(-1 / (96 * sqrt(3)), -1 / (45 * pi * sqrt(3)))
  )
  points <- c(1e-4, 2e-3 + c(-1e-9, 0, 1e-9), 5e-3 + c(-1e-9, 0, 1e-9), 1e-2)
  for (dim in 2:3) {
    for (method in names(coefficients)) {
      expect_identical(.history_small_gain_coeffs(method, dim)[3L], coefficients[[method]][dim - 1L])
      gains <- vapply(points, .history_chance_gain, numeric(1L), method, dim)
      expect_true(all(diff(gains) > 0))
      expect_lt(max(abs(gains - (psi(points, method, dim) - p_guess(method)))), 2e-14)
    }
    for (edge in c(2e-3, 5e-3)) {
      ratio <- vapply(edge + c(-1e-9, 0, 1e-9), function(d) {
        isopower_threshold("triangle", "tetrad", d, dim)
      }, numeric(1L))
      expect_lt(max(abs(ratio - ratio[2L])), 1e-8)
    }
  }
  for (d in points) expect_null(isopower_threshold("triangle", "hexad", d))
})
