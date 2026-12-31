# S3 methods & validation tests for sensbayes_fit (zero cmdstanr dependency).

test_that("summary, print, hdi, prob_similar, prob_different, and plot work on Tier 1 fits", {
  fit1 <- discrim_bayes(18, 30, method = "triangle")
  expect_s3_class(fit1, "sensbayes_fit")

  s1 <- summary(fit1)
  expect_true(is.data.frame(s1))
  expect_true("d_prime" %in% rownames(s1))
  expect_true(all(c("mean", "sd", "median", "hdi_low", "hdi_high") %in% names(s1)))

  ci95 <- hdi(fit1, prob = 0.95)
  ci89 <- hdi(fit1, prob = 0.89)
  expect_lte(ci95[1L], ci89[1L])
  expect_gte(ci95[2L], ci89[2L])
  expect_lt(abs(prob_similar(fit1, 1.0) + prob_different(fit1, 1.0) - 1.0), 1e-12)

  out <- capture.output(print(fit1))
  expect_true(any(grepl("sensbayes_fit", out)))

  p1 <- plot(fit1, rope = 1.0)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    expect_s3_class(p1, "ggplot")
  }

  # 2D fit summary includes tau row
  fit2 <- discrim_bayes(method = "AnotA", x1 = 16, n1 = 20, x2 = 4, n2 = 20)
  s2 <- summary(fit2)
  expect_true(all(c("d_prime", "tau") %in% rownames(s2)))
})

test_that("custom priors, hdi_prob isolation, and input validation behave cleanly", {
  f_unif <- discrim_bayes(18, 30, method = "triangle", dprime_prior = prior_uniform(0, 6))
  f_tn <- discrim_bayes(18, 30, method = "triangle", dprime_prior = prior_truncated_normal(1, 1, 0, 8))
  expect_true(f_unif$mean > 0.5 && f_unif$mean < 3.5)
  expect_true(f_tn$mean > 0.5 && f_tn$mean < 3.5)

  # Narrow bounded priors and bounded tau_prior stay exact and within support
  f_narrow <- discrim_bayes(6, 10, method = "triangle", dprime_prior = prior_uniform(3.01, 3.02))
  expect_lt(abs(f_narrow$mean - 3.014987), 1e-5)
  expect_lt(abs(f_narrow$sd - 0.002887), 1e-5)
  expect_gte(f_narrow$hdi_95[1L], 3.01)
  expect_lte(f_narrow$hdi_95[2L], 3.02)

  f_tau <- discrim_bayes(
    method = "AnotA", hits = 20, n_a = 30, false_alarms = 8, n_not_a = 30,
    tau_prior = prior_uniform(0, 1)
  )
  expect_lt(abs(f_tau$mean - 0.991841), 1e-5)
  expect_lt(abs(f_tau$sd - 0.310426), 1e-5)

  # hdi_prob != 0.95 does not corrupt hdi_95 or hdi(fit, prob = 0.95)
  f80 <- discrim_bayes(18, 30, method = "triangle", hdi_prob = 0.80)
  f95 <- discrim_bayes(18, 30, method = "triangle", hdi_prob = 0.95)
  expect_lt(max(abs(f80$hdi_95 - f95$hdi_95)), 1e-12)
  expect_lt(max(abs(unname(hdi(f80, prob = 0.95)) - f95$hdi_95)), 1e-12)
  ci80 <- hdi(f80)
  expect_gt((f80$hdi_95[2L] - f80$hdi_95[1L]) - (ci80[2L] - ci80[1L]), 0.1)

  # Empty prior support intersection & reversed 2D bounds raise errors
  expect_error(discrim_bayes(15, 30, method = "triangle", dprime_prior = prior_uniform(9, 12)))
  expect_error(discrim_bayes(
    method = "AnotA", hits = 20, n_a = 30, false_alarms = 8, n_not_a = 30,
    dprime_bounds = c(5, 1)
  ))

  expect_error(discrim_bayes(31, 30, method = "triangle"))
  expect_error(discrim_bayes(-1, 30, method = "triangle"))
  expect_error(normalize_protocol("unknown_proto"))

  # Internal hierarchical validation helpers (checked without needing cmdstanr)
  expect_error(sensBayes:::.validate_int_vec(c(1.5, 2), "correct"))
  expect_error(sensBayes:::.validate_int_vec(factor(c(1, 2)), "correct"))
  expect_error(sensBayes:::.validate_int_vec(c(1, NA), "correct"))
  enc <- sensBayes:::.encode_group_r(c(10, 2, 1, 10), 4L, "panelist_id")
  expect_identical(enc$labels, c("1", "2", "10"))
  expect_true(is.na(sensBayes:::.safe_max_r(c(1.001, NA_real_))))
  expect_true(is.na(sensBayes:::.safe_min_r(c(1000, NaN))))
})


test_that("empirical HDI of small draws spans their minimum and maximum", {
  expect_equal(sensBayes:::.hdi_from_samples(c(3, 1, 2), prob = 0.95), c(1, 3))
})


test_that("Tier 2 validates counts, priors and supplied group elements before sampling", {
  expect_error(hierarchical_discrim(5, 10), "at least 2 distinct panelists")
  expect_error(hierarchical_discrim(c(TRUE, FALSE), c(10, 10)), "integer")
  expect_error(hierarchical_discrim(c(10, 2^31), c(10, 10)), "integer counts")
  expect_error(hierarchical_discrim(c(5, 5), c(10, 10), mu_prior = list()), "mu_prior")
  expect_error(
    hierarchical_discrim(c(5, 5), c(10, 10), panelist_id = list("A", NULL)),
    "panelist_id"
  )
  expect_error(
    hierarchical_discrim(c(5, 5), c(10, 10), batch_id = c(1, Inf)), "batch_id"
  )
  expect_error(
    hierarchical_discrim(c(5, 5), c(10, 10), session_id = c(1, NaN)), "session_id"
  )
  expect_error(
    hierarchical_discrim(c(5, 5), c(10, 10), product_pair = c("a", "")), "product_pair"
  )
})

test_that("posterior methods validate inputs and restrict warnings to actual supports", {
  t1 <- discrim_bayes(5, 10)
  expect_error(hdi(t1, prob = NA_real_), "prob")
  expect_error(prob_similar(t1, Inf), "finite")
  expect_error(prob_different(t1, NA_real_), "finite")
  expect_warning(prob_different(t1, 0), "lower bound 0")
  fit <- structure(list(
    is_hierarchical = TRUE, mu_prior_is_nonnegative = TRUE,
    draws = data.frame(dprime_pop = c(0.7, 0.8), sigma_dprime = c(0.3, 0.5),
                       .chain = c(1, 1), .iteration = c(1, 2), .draw = c(1, 2))
  ), class = "sensbayes_fit")
  expect_warning(prob_different(fit, log(2)), "log\\(2\\)")
  expect_no_warning(prob_different(fit, 0.5, param = "sigma_dprime"))
  expect_error(hdi(fit, param = ".chain"), "Unknown parameter")
  expect_error(prob_similar(fit, 1, param = ".iteration"), "Unknown parameter")
  expect_error(prob_different(fit, 1, param = ".draw"), "Unknown parameter")
})


test_that("base R plots can shade intervals narrower than the grid", {
  fit <- discrim_bayes(18, 30, method = "triangle")
  grid <- fit$d_grid
  idx <- length(grid) %/% 2L
  fit$hdi_95 <- grid[idx] + c(0.25, 0.75) * (grid[idx + 1L] - grid[idx])
  expect_false(any(grid > fit$hdi_95[1L] & grid < fit$hdi_95[2L]))

  base_plot <- getS3method("plot", "sensbayes_fit")
  plot_env <- new.env(parent = environment(base_plot))
  plot_env$requireNamespace <- function(...) FALSE
  environment(base_plot) <- plot_env

  file <- tempfile(fileext = ".pdf")
  grDevices::pdf(file)
  tryCatch(expect_invisible(base_plot(fit)), finally = grDevices::dev.off())
  expect_gt(file.info(file)$size, 100)
  unlink(file)
})

test_that("plot shades the active side of the gapped 2-AC HDI edge", {
  previous <- options(warn = 2)
  on.exit(options(previous), add = TRUE)
  prior <- prior_mixture(list(prior_uniform(-3, -2), prior_uniform(2, 3)), c(.5, .5))
  fit <- discrim_bayes(method = "twoac", data = c(40, 5, 3), dprime_prior = prior)
  edge <- fit$d_pdf[fit$d_grid == -2]
  expect_true(edge[1L] > 0 && edge[2L] == 0)

  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off(), add = TRUE)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    expect_no_warning(figure <- plot(fit))
    expect_no_warning(print(figure))
    area <- ggplot2::ggplot_build(figure)$data[[1L]]
    expect_equal(area$ymax[area$x == -2], edge[1L], tolerance = 1e-12)
  }

  render <- getS3method("plot", "sensbayes_fit")
  scope <- new.env(parent = environment(render))
  scope$requireNamespace <- function(package, ...) FALSE
  environment(render) <- scope
  polygon <- NULL
  local_mocked_bindings(
    polygon = function(x, y, ...) polygon <<- list(x = x, y = y),
    .package = "graphics"
  )
  expect_no_warning(render(fit))
  expect_equal(max(polygon$y[polygon$x == -2]), edge[1L], tolerance = 1e-12)
})

test_that("print.sensbayes_fit reads diagnostics$divergences or legacy num_divergent", {
  mk_fit <- function(diag) {
    structure(
      list(
        protocol = "triangle",
        dim = 1L,
        engine = "stan",
        is_hierarchical = TRUE,
        scalar_params = c("dprime_pop"),
        draws = data.frame(dprime_pop = c(0.8, 1.0, 1.2, 1.4)),
        diagnostics = diag
      ),
      class = "sensbayes_fit"
    )
  }
  out_div <- capture.output(print(mk_fit(list(divergences = 3L, max_rhat = 1.0012))))
  expect_true(any(grepl("divergences = 3, max_rhat = 1\\.0012", out_div)))
  out_legacy <- capture.output(print(mk_fit(list(num_divergent = 2L, max_rhat = 1.0034))))
  expect_true(any(grepl("divergences = 2, max_rhat = 1\\.0034", out_legacy)))
})
