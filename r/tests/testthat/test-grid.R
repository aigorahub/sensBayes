# Tier 1 exact quadrature vs bundled shared/test_cases.json
# reference posteriors, warmed timing across all 9 protocols, and lazy cmdstanr.

load_bundled_test_cases <- function() {
  path <- test_path("fixtures", "test_cases.json")
  expect_true(file.exists(path))
  jsonlite::fromJSON(path, simplifyVector = FALSE)
}

test_that("Tier 1 matches embedded brute-force reference posteriors on all 1D cases (< 1e-4)", {
  tc <- load_bundled_test_cases()
  tol <- 1e-4

  for (proto in names(tc$unreplicated_1d)) {
    for (case in tc$unreplicated_1d[[proto]]) {
      ref <- case$reference_posterior
      fit <- discrim_bayes(case$k, case$n, method = proto)
      ci <- hdi(fit, prob = 0.95)
      label <- sprintf("%s/%s", proto, case$name)

      expect_lt(abs(fit$mean - ref$mean), tol, label = paste(label, "mean"))
      expect_lt(abs(fit$median - ref$median), tol, label = paste(label, "median"))
      expect_lt(abs(fit$sd - ref$sd), tol, label = paste(label, "sd"))
      expect_lt(abs(unname(ci[1L]) - ref$hdi_95[[1L]]), tol, label = paste(label, "hdi_lo"))
      expect_lt(abs(unname(ci[2L]) - ref$hdi_95[[2L]]), tol, label = paste(label, "hdi_hi"))
      expect_lt(abs(prob_similar(fit, 1.0) - ref$prob_similar_1), tol, label = paste(label, "psim"))
      expect_lt(abs(prob_different(fit, 1.0) - ref$prob_different_1), tol, label = paste(label, "pdiff"))
    }
  }
})

test_that("Tier 1 matches embedded brute-force reference posteriors on all 2D cases (< 1e-4)", {
  tc <- load_bundled_test_cases()
  tol <- 1e-4

  for (proto in names(tc$unreplicated_2d)) {
    for (case in tc$unreplicated_2d[[proto]]) {
      ref <- case$reference_posterior
      if (proto == "anota") {
        fit <- discrim_bayes(
          method = "AnotA",
          x1 = case$hits,
          n1 = case$n_a,
          x2 = case$false_alarms,
          n2 = case$n_not_a
        )
      } else if (proto == "samediff") {
        fit <- discrim_bayes(
          method = "samediff",
          data = c(case$ss, case$ds, case$sd, case$dd)
        )
      } else {
        fit <- discrim_bayes(
          method = "twoAC",
          data = c(case$n_a, case$n_no_pref, case$n_b)
        )
      }
      ci <- hdi(fit, prob = 0.95)
      label <- sprintf("%s/%s", proto, case$name)

      expect_lt(abs(fit$mean - ref$mean), tol, label = paste(label, "mean"))
      expect_lt(abs(fit$median - ref$median), tol, label = paste(label, "median"))
      expect_lt(abs(fit$sd - ref$sd), tol, label = paste(label, "sd"))
      expect_lt(abs(unname(ci[1L]) - ref$hdi_95[[1L]]), tol, label = paste(label, "hdi_lo"))
      expect_lt(abs(unname(ci[2L]) - ref$hdi_95[[2L]]), tol, label = paste(label, "hdi_hi"))
      expect_lt(abs(prob_similar(fit, 1.0) - ref$prob_similar_1), tol, label = paste(label, "psim"))
      expect_lt(abs(prob_different(fit, 1.0) - ref$prob_different_1), tol, label = paste(label, "pdiff"))
      expect_true(is.finite(fit$tau_summary$mean))
      expect_gte(fit$tau_summary$sd, 0)
    }
  }
})

test_that("AnotA follows sensR::AnotA x2 = false_alarms semantics and 2-AC supports signed priors", {
  strong <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 3, n2 = 20)
  weak <- discrim_bayes(method = "AnotA", x1 = 3, n1 = 20, x2 = 16, n2 = 20)
  expect_gt(strong$mean, 1.3)
  expect_lt(weak$mean, 0.25)

  # Alias form hits/false_alarms matches x1/x2 identically
  strong_alias <- discrim_bayes(
    method = "A-not-A", hits = 16, n_a = 20, false_alarms = 3, n_not_a = 20
  )
  expect_lt(abs(strong$mean - strong_alias$mean), 1e-12)

  # Signed prior on 2-AC
  neg_fit <- discrim_bayes(
    method = "twoAC",
    data = c(25, 5, 4),
    dprime_prior = prior_normal(0, 2)
  )
  expect_lt(neg_fit$mean, -0.5)
})

test_that("Tier 1 2D handles narrow custom priors, small-tau ridges, and large-n accurately", {
  # Narrow tau prior on A-not-A (must not prune posterior mass before conditional mode polish)
  r_anota <- discrim_bayes(
    method = "AnotA",
    hits = 5, n_a = 10, false_alarms = 12, n_not_a = 100,
    dprime_prior = prior_truncated_normal(2.0, 0.3, 0.0, 8.0),
    tau_prior = prior_normal(0.5, 0.05)
  )
  expect_lt(abs(r_anota$mean - 1.492431), 1e-4)
  expect_lt(abs(r_anota$sd - 0.242878), 1e-4)

  # Signed Normal priors on narrow-ridge n=10,000 2-AC (must keep mode/lp_mode synchronized)
  r_twoac1 <- discrim_bayes(
    method = "twoAC",
    data = c(3469, 125, 6406),
    dprime_prior = prior_normal(0.5, 1.0)
  )
  expect_lt(abs(r_twoac1$mean - 0.533034), 1e-4)
  expect_lt(abs(r_twoac1$sd - 0.018064), 1e-4)

  r_twoac2 <- discrim_bayes(
    method = "twoAC",
    data = c(1578, 60, 8362),
    dprime_prior = prior_normal(0.0, 0.5)
  )
  expect_lt(abs(r_twoac2$mean - 1.399533), 1e-4)
  expect_lt(abs(r_twoac2$sd - 0.021138), 1e-4)

  # Large-n (> 20,000) 2-AC and same-different stay finite and accurate
  r_big_twoac <- discrim_bayes(method = "twoAC", data = c(11000, 300, 13700))
  expect_lt(abs(r_big_twoac$mean - 0.192032), 1e-4)
  expect_lt(abs(r_big_twoac$sd - 0.011180), 1e-4)

  r_big_sd <- discrim_bayes(method = "samediff", data = c(10000, 10000, 6000, 14000))
  expect_lt(abs(r_big_sd$mean - 1.541305), 1e-4)
  expect_lt(abs(r_big_sd$sd - 0.020556), 1e-4)

  # Upper-tau ridge-exit cliff cases (zero preference count, positive & signed)
  r_cliff_signed <- discrim_bayes(
    method = "twoAC",
    data = c(2000, 8000, 0),
    dprime_prior = prior_normal(0, 2)
  )
  expect_lt(abs(r_cliff_signed$mean - (-2.557973)), 1e-4)
  expect_lt(abs(r_cliff_signed$sd - 0.434082), 1e-4)

  r_cliff_3k <- discrim_bayes(method = "twoAC", data = c(0, 2700, 300))
  expect_lt(abs(r_cliff_3k$mean - 1.958589), 1e-4)
  expect_lt(abs(r_cliff_3k$sd - 0.405265), 1e-4)

  r_cliff_10k <- discrim_bayes(method = "twoAC", data = c(0, 6500, 3500))
  expect_lt(abs(r_cliff_10k$mean - 2.791950), 1e-4)
  expect_lt(abs(r_cliff_10k$sd - 0.408219), 1e-4)

  # Narrow-sigma tail probabilities near d' = 1 must not merge outer panels by domain span
  r_tail1 <- discrim_bayes(method = "twoAC", data = c(1800, 1000, 7200))
  expect_lt(abs(prob_similar(r_tail1, 1.0) - 0.000663657), 1e-4)

  r_tail2 <- discrim_bayes(method = "twoAC", data = c(1600, 1000, 7400))
  expect_lt(prob_similar(r_tail2, 1.0), 1e-5)
})

test_that("Tier 1 warmed runtime stays fast across all nine protocols", {
  skip_on_cran()
  # GitHub's shared runners can exceed 5 ms even on workflow-only changes.
  limit_ms <- if (identical(Sys.getenv("CI"), "true")) 10 else 5
  calls <- list(
    twoafc = function() discrim_bayes(24, 30, method = "twoAFC"),
    threeafc = function() discrim_bayes(22, 30, method = "threeAFC"),
    duotrio = function() discrim_bayes(21, 30, method = "duotrio"),
    triangle = function() discrim_bayes(18, 30, method = "triangle"),
    tetrad = function() discrim_bayes(20, 30, method = "tetrad"),
    hexad = function() discrim_bayes(13, 30, method = "hexad"),
    anota = function() discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 5, n2 = 20),
    samediff = function() discrim_bayes(method = "samediff", data = c(16, 4, 7, 13)),
    twoac = function() discrim_bayes(method = "twoAC", data = c(4, 8, 18))
  )
  for (nm in names(calls)) {
    fn <- calls[[nm]]
    for (w in seq_len(3L)) fn() # warm up R JIT byte-compiler
    # Measure 5 batches of 10 calls to avoid 1 ms proc.time() tick quantization.
    batch_ms <- numeric(5L)
    for (b in seq_along(batch_ms)) {
      t0 <- proc.time()[["elapsed"]]
      for (i in seq_len(10L)) fn()
      batch_ms[b] <- (proc.time()[["elapsed"]] - t0) * 100
    }
    med_ms <- stats::median(batch_ms)
    expect_lt(med_ms, limit_ms, label = sprintf("%s median %.3f ms", nm, med_ms))
  }
})

test_that("cmdstanr is strictly in Suggests (never Imports or Depends)", {
  desc <- utils::packageDescription("sensBayes")
  expect_false(grepl("cmdstanr", paste(desc$Depends, desc$Imports, collapse = " ")))
  expect_true(grepl("cmdstanr", desc$Suggests))
})


test_that("integration rejects narrow intervals and zero-mass priors", {
  counts <- list(method = "anota", hits = 3, n_a = 20, false_alarms = 16, n_not_a = 20)
  expect_error(
    do.call(discrim_bayes, c(counts, list(tau_bounds = c(1, 1 + 4e-15)))),
    "integration width"
  )
  expect_error(
    discrim_bayes(4, 10, dprime_prior = prior_normal(1e150, 1)),
    "zero probability mass"
  )
  expect_error(
    do.call(discrim_bayes, c(counts, list(tau_prior = prior_normal(1e200, 1)))),
    "zero probability mass"
  )
})

test_that("signed A-not-A records its domain and only custom truncation warns", {
  counts <- list(method = "anota", hits = 3, n_a = 20, false_alarms = 16, n_not_a = 20)
  expect_no_warning(flat <- discrim_bayes(4, 10))
  expect_no_warning(default <- do.call(discrim_bayes, counts))
  expect_no_warning({
    signed <- do.call(discrim_bayes, c(counts, list(dprime_prior = prior_normal(0, 2))))
  })
  expect_equal(flat$integration_bounds, list(d_prime = c(0, 8)))
  expect_equal(default$integration_bounds, list(d_prime = c(0, 8), tau = c(-5, 5)))
  expect_equal(signed$integration_bounds, list(d_prime = c(-8, 8), tau = c(-5, 5)))
  expect_lt(abs(signed$mean - (-1.80971)), 1e-4)
  expect_lt(abs(signed$sd - 0.45325), 1e-4)
  expect_warning(discrim_bayes(4, 10, dprime_prior = prior_uniform(0, 10)), "20.00% mass")
  expect_warning(
    do.call(discrim_bayes, c(counts, list(tau_bounds = c(-1, 1)))),
    "tau prior.*outside"
  )
})

test_that("priors require finite scalar location and scale and valid bounds", {
  expect_error(prior_normal(loc = NaN), "loc")
  expect_error(prior_half_normal(Inf), "scale")
  expect_error(prior_truncated_normal(loc = c(0, 1)), "loc")
  expect_error(prior_truncated_normal(scale = Inf), "scale")
  expect_error(prior_truncated_normal(lower = c(0, -1)), "bounds")
  expect_error(prior_uniform(NA_real_, 2), "finite")
  expect_equal(prior_truncated_normal(0, 1.5, 0, Inf)$upper, Inf)
  expect_equal(prior_truncated_normal(0, 1.5, -Inf, 0)$lower, -Inf)
})

test_that("extreme truncated-normal location retains the posterior tilt", {
  prior <- prior_truncated_normal(1e20, 1e10, 0, 1)
  fit <- discrim_bayes(10, 10, method = "twoafc", dprime_prior = prior)
  kernel <- function(x) exp(x - 1) * stats::pnorm(x / sqrt(2))^10
  expected <- stats::integrate(function(x) x * kernel(x), 0, 1)$value /
    stats::integrate(kernel, 0, 1)$value
  expect_gt(fit$mean, 0.58)
  expect_equal(fit$mean, expected, tolerance = 1e-9)

  narrow <- sensBayes:::.normal_interval_log_kernel(0, 0.0014, 0, 1)
  reference <- stats::integrate(function(x) exp(-x^2 / 2), 0, 0.0014)$value
  expect_equal(exp(narrow), reference, tolerance = 1e-13)

  flat <- prior_truncated_normal(1e16, 1e16, 0, 1)
  expect_equal(sensBayes:::.prior_mass_outside(c(0, 0.9999), flat), 1e-4,
               tolerance = 1e-10)
  expect_no_warning(discrim_bayes(10, 10, dprime_prior = flat,
                                  dprime_bounds = c(0, 0.9999)))
})

test_that("far normal and truncated normal priors match on effective bounds", {
  expect_warning(
    fit <- discrim_bayes(10, 10, method = "twoafc",
                         dprime_prior = prior_normal(1e20, 1e10), dprime_bounds = c(0, 1)),
    "mass outside integration bounds"
  )
  truncated <- discrim_bayes(10, 10, method = "twoafc",
                              dprime_prior = prior_truncated_normal(1e20, 1e10, 0, 1))
  expect_equal(fit$mean, 0.797157296, tolerance = 1e-9)
  expect_identical(fit$mean, truncated$mean)
})


test_that("gapped 2-AC HDIs end on the active support in both directions", {
  prior <- prior_mixture(list(prior_uniform(-3, -2), prior_uniform(2, 3)), c(.5, .5))
  for (data in list(c(40, 5, 3), c(3, 5, 40))) {
    fit <- discrim_bayes(method = "twoac", data = data, dprime_prior = prior, hdi_prob = .8)
    # Independent 96-point Gauss-Legendre integration of the 2-AC likelihood.
    for (prob in c(.95, .8)) {
      endpoint <- if (prob == .95) 2.537100957957 else 2.331910538854
      expected <- if (data[1L] > data[3L]) c(-endpoint, -2) else c(2, endpoint)
      actual <- unname(hdi(fit, prob))
      expect_lt(max(abs(actual - expected)), 4e-6)
      edge <- if (data[1L] > data[3L]) 2L else 1L
      expect_identical(actual[edge], expected[edge])
    }
    row <- summary(fit)[1L, ]
    expect_equal(c(row$hdi_low, row$hdi_high), unname(hdi(fit, .8)), tolerance = 1e-12)
    expect_identical(row$median, fit$median)
  }
})

test_that("joint clipping leaves the 2-AC HDI on the right component", {
  prior <- prior_mixture(list(prior_uniform(-3, -2), prior_uniform(2, 3)), c(.5, .5))
  expect_warning(
    fit <- discrim_bayes(method = "twoac", data = c(5, 0, 5), dprime_prior = prior,
                       dprime_bounds = c(.8, 3)),
    "mass outside integration bounds"
  )
  for (prob in c(.95, .8)) {
    actual <- unname(hdi(fit, prob))
    expect_identical(actual[1L], 2)
    expected <- if (prob == .95) 2.418241964923 else 2.232718928177
    expect_lt(abs(actual[2L] - expected), 4e-6)
  }
})

test_that("gapped 2-AC fits match independent shortest interval endpoints", {
  priors <- list(prior_uniform(-3, -2), prior_uniform(2, 3))
  fixtures <- rbind(c(.50, -2.418241963005, 2.418241966841),
                    c(.96, -2.612803443634, -2),
                    c(.94, -2.508121281110, 2.118890706785),
                    c(.70, -2.464231612610, 2.348442712036),
                    c(1e-13, 2, 2.418241964923),
                    c(.001, 2, 2.420723828910),
                    c(.999, -2.420723828910, -2))
  for (i in seq_len(nrow(fixtures))) {
    left_weight <- fixtures[i, 1L]
    prior <- prior_mixture(priors, c(left_weight, 1 - left_weight))
    fit <- discrim_bayes(method = "twoac", data = c(5, 0, 5), dprime_prior = prior)
    bounds <- unname(hdi(fit))
    expect_lt(max(abs(bounds - fixtures[i, 2:3])), 4e-5)
    mass <- prob_similar(fit, bounds[2L]) - prob_similar(fit, bounds[1L])
    expect_lt(abs(mass - .95), 3e-7)
    if (left_weight == .50) {
      expect_equal(prob_similar(fit, fit$median), .5, tolerance = 1e-12)
      left <- fit$d_pdf[fit$d_grid == -2]
      right <- fit$d_pdf[fit$d_grid == 2]
      expect_true(left[1L] > 0 && left[2L] == 0)
      expect_true(right[1L] == 0 && right[2L] > 0)
    }
  }
})

test_that("forced-choice HDIs respect atomic and gapped prior support", {
  upper <- c(triangle = 2.18882154, tetrad = 2.08813609, twoafc = 2.07421250)
  for (method in names(upper)) {
    fit <- discrim_bayes(0, 30, method = method, dprime_prior = prior_uniform(2, 3))
    expect_lt(max(abs(unname(hdi(fit)) - c(2, upper[[method]]))), 2e-7)
  }
  prior <- prior_mixture(list(prior_uniform(0, .5), prior_uniform(2, 3)), c(.6, .4))
  fit <- discrim_bayes(18, 30, method = "triangle", dprime_prior = prior)
  expect_lt(max(abs(unname(hdi(fit)) - c(2, 2.9528687))), 3e-7)
  mass <- prob_similar(fit, hdi(fit)[2L]) - prob_similar(fit, hdi(fit)[1L])
  expect_lt(abs(mass - .95), 1e-7)
})

test_that("scalar and vector inverses choose active densities at duplicate knots", {
  x <- c(-1, 0, 0, 1, 1, 2)
  pdf <- c(0, 0, 1, 1, 0, 0)
  cdf <- c(0, 0, 0, 1, 1, 1)
  one_sided <- sensBayes:::.one_sided_inverse
  expect_identical(one_sided(0, x, pdf, cdf, TRUE), c(0, 1))
  expect_identical(one_sided(1, x, pdf, cdf, FALSE), c(1, 1))
  expect_identical(one_sided(0, x, pdf, cdf, FALSE), c(-1, 0))
  expect_identical(one_sided(1, x, pdf, cdf, TRUE), c(2, 0))
  vec <- sensBayes:::.inverse_cdf_vec
  expect_identical(vec(c(0, 1), x, pdf, cdf, TRUE), list(x = c(0, 2), density = c(1, 0)))
  expect_identical(vec(c(0, 1), x, pdf, cdf, FALSE), list(x = c(-1, 1), density = c(0, 1)))
  bounds <- sensBayes:::.hdi_from_grid(x, pdf, cdf, .8)
  expect_true(bounds[1L] >= 0 && bounds[2L] <= 1)
  expect_equal(diff(bounds), .8, tolerance = 1e-12)
})

test_that("a gap beside a tiny component bypasses the single-peak shortcut", {
  tiny <- 1e-13
  x <- c(0, tiny, tiny, 1e12, 1e12, 1.2e12)
  height <- (1 - tiny) / 2e11
  pdf <- c(1, 1, 0, 0, height, height)
  cdf <- c(0, tiny, tiny, tiny, tiny, 1)
  bounds <- sensBayes:::.hdi_from_grid(x, pdf, cdf, .95)
  expect_true(bounds[1L] >= 1e12 && bounds[2L] <= 1.2e12)
  expect_equal(diff(bounds), .95 / height, tolerance = 1e-12)
})

test_that("the HDI scans past flat shoulders with interior density jumps", {
  hdi_grid <- sensBayes:::.hdi_from_grid
  x <- c(0, 1, 1, 2)
  expect_equal(hdi_grid(x, c(.25, .25, .75, .75), c(0, .25, .25, 1), .125),
               c(1, 7 / 6), tolerance = 1e-12)
  expect_equal(hdi_grid(x, c(.75, .75, .25, .25), c(0, .75, .75, 1), .125),
               c(0, 1 / 6), tolerance = 1e-12)
})

test_that("the HDI scans past continuous flat shoulders", {
  hdi_grid <- sensBayes:::.hdi_from_grid
  x <- 0:3
  pdf <- c(1 / 6, 1 / 6, .5, .5)
  cdf <- c(0, 1 / 6, .5, 1)
  left <- hdi_grid(x, pdf, cdf, .125)
  right <- hdi_grid(x, rev(pdf), 1 - rev(cdf), .125)
  expect_true(left[1L] >= 2 && left[2L] <= 3)
  expect_true(right[1L] >= 0 && right[2L] <= 1)
  expect_equal(diff(left), .25, tolerance = 1e-12)
  expect_equal(diff(right), .25, tolerance = 1e-12)
})

test_that("mixtures reject quadrature panels with coincident nodes", {
  prior <- prior_mixture(list(prior_uniform(1000, 1000 + 2^-37),
                              prior_uniform(1001, 1002)), c(.5, .5))
  expect_error(discrim_bayes(1, 1, method = "twoafc", dprime_bounds = c(1000, 1002),
                             dprime_prior = prior), "quadrature panel is unresolved")
})

test_that("the HDI rejects probabilities below CDF resolution on disjoint support", {
  x <- c(0, 1, 1, 2, 2, 3)
  pdf <- c(.5, .5, 0, 0, .5, .5)
  cdf <- c(0, .5, .5, .5, .5, 1)
  expect_error(sensBayes:::.hdi_from_grid(x, pdf, cdf, 1e-18),
               "below float64 CDF resolution")
})

test_that("HDI rejects zero-width candidates on shifted and unshifted disjoint support", {
  pdf <- c(.5, .5, 0, 0, .5, .5)
  cdf <- c(0, .5, .5, .5, .5, 1)
  for (shift in c(2, 0)) {
    x <- c(0, 1, 1, 2, 2, 3) + shift
    expect_error(sensBayes:::.hdi_from_grid(x, pdf, cdf, 1e-16),
                 "HDI endpoints are unresolved")
  }
})

test_that("the narrow uniform mixture rejects only the unresolved HDI in the fixture", {
  width <- 2^-34
  prior <- prior_mixture(list(prior_uniform(1000, 1000 + width),
                              prior_uniform(1001, 1001 + width)), c(.5, .5))
  fit <- discrim_bayes(1, 1, method = "twoafc", dprime_prior = prior,
                       dprime_bounds = c(1000, 1002))
  for (prob in c(.95, .5)) {
    bounds <- unname(hdi(fit, prob))
    expect_true(bounds[1L] >= 1000 && bounds[1L] < bounds[2L] && bounds[2L] <= 1001 + width)
  }
  expect_error(hdi(fit, .0001), "HDI endpoints are unresolved")
})

test_that("HDI retains the deliberate sub-ULP point support", {
  lo <- 1e10
  expect_warning(
    fit <- discrim_bayes(1, 1, method = "twoafc", dprime_prior = prior_half_normal(),
                         dprime_bounds = c(lo, lo + 8)),
    "mass outside integration bounds"
  )
  expect_identical(unname(hdi(fit, .95)), c(lo, lo))
  expect_identical(unname(hdi(fit, .5)), c(lo, lo))
  expect_error(hdi(fit, 1e-18), "below float64 CDF resolution")
})


test_that("signed A-not-A mixtures rebuild panels with a custom criterion prior", {
  atoms <- list(prior_normal(1, .4), prior_normal(0, 2))
  prior <- prior_mixture(atoms, c(.8, .2))
  for (counts in list(c(96, 100, 36), c(193, 200, 75))) {
    fit_with <- function(dp) {
      discrim_bayes(method = "anota", hits = counts[1L], n_a = counts[2L],
                    false_alarms = counts[3L], n_not_a = counts[2L],
                    tau_prior = prior_half_normal(1), dprime_prior = dp)
    }
    fit <- fit_with(prior)
    separate <- lapply(atoms, fit_with)
    joint <- log(prior$weights) + vapply(separate, function(x) x$log_marginal_likelihood, numeric(1L))
    evidence <- max(joint) + log(sum(exp(joint - max(joint))))
    weights <- exp(joint - evidence)
    expect_lt(abs(fit$log_marginal_likelihood - evidence), 1e-11)
    expect_lt(abs(fit$mean - sum(weights * vapply(separate, function(x) x$mean, numeric(1L)))), 1e-11)
    expect_lt(abs(sum(fit$d_weights * fit$d_pdf) - 1), 1e-12)
    expect_true(all(diff(fit$d_grid) >= 0))
  }
})

test_that("half-normal densities and evidence ignore an extraneous location", {
  expected <- prior_half_normal(1.5)
  altered <- expected
  altered$loc <- 9
  x <- c(0, .1, 1, 2)
  mix <- function(q) prior_mixture(list(q, prior_uniform(0, 2)), c(.8, .2))
  expect_identical(.log_prior_vec(x, mix(altered)), .log_prior_vec(x, mix(expected)))
  fit_with <- function(q) discrim_bayes(20, 30, "triangle", dprime_prior = q, dprime_bounds = c(1e-6, 8))
  first <- fit_with(expected)
  second <- fit_with(altered)
  expect_identical(second$log_marginal_likelihood, first$log_marginal_likelihood)
  expect_identical(second$d_pdf, first$d_pdf)
})

test_that("narrow boundary priors retain a secondary interior posterior peak", {
  scale <- 0.0777743029192741
  fit <- discrim_bayes(2548, 5000, "triangle",
                       dprime_prior = prior_truncated_normal(-1, scale))
  density <- function(d) exp(2548 * (log(psi(d, "triangle")) - log(1 / 3)) +
    2452 * (log1m_psi(d, "triangle") - log(2 / 3)) - d * (d + 2) / (2 * scale^2))
  limits <- c(0, .01, .5, .9, 1.1, 8)
  moments <- function(power) vapply(seq_len(length(limits) - 1L), function(i) {
    stats::integrate(function(d) d^power * density(d), limits[i], limits[i + 1L],
                     abs.tol = 1e-12)$value
  }, numeric(1L))
  mass <- moments(0)
  expect_lt(abs(fit$mean - sum(moments(1)) / sum(mass)), 1e-8)
  expect_lt(abs(prob_similar(fit, .5) - sum(mass[1:2]) / sum(mass)), 1e-8)
})

test_that("Tetrad boundary scans resolve both posterior modes", {
  prior <- prior_truncated_normal(-0.9573, 0.08753, lower = 0)
  fit <- discrim_bayes(706, 1040, "tetrad", dprime_prior = prior)
  # Independent adaptive integration of the likelihood times the prior.
  expect_lt(abs(fit$mean - 0.5840096683356668), 1e-8)
})

test_that("two-dimensional count arguments match the Python conventions", {
  counts <- list(
    anota = list(hits = 5L, n_a = 10L, false_alarms = 2L, n_not_a = 12L),
    samediff = list(data = c(16L, 4L, 7L, 13L)),
    twoac = list(data = c(5L, 2L, 10L))
  )
  for (method in names(counts)) {
    for (extra in list(list(correct = 0L), list(total = 1L))) {
      expect_error(do.call(discrim_bayes, c(list(method = method), counts[[method]], extra)),
                   "does not accept correct or total")
    }
  }
  expect_error(discrim_bayes(method = "anota", data = c(5, 10, 2, 12)), "named counts")
  dims <- if (identical(Sys.getenv("NOT_CRAN"), "true")) 1:2 else 1L
  for (dim in dims) {
    named <- discrim_bayes(method = "samediff", nsamesame = 16L, ndiffsame = 4L,
                          nsamediff = 7L, ndiffdiff = 13L, dim = dim)
    vector <- discrim_bayes(method = "samediff", data = c(16L, 4L, 7L, 13L), dim = dim)
    expect_identical(named, vector)
  }
  expect_error(discrim_bayes(method = "samediff", data = c(16, 4, 7, 13),
                            nsamesame = 0L), "data or named counts")
})
