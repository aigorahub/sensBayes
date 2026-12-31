# Stan integration tests (direct-prior unreplicated oracle +
# Tier 2 hierarchical Stan convergence, 3-SD recovery, and extra random effects).

skip_without_cmdstan <- function() {
  skip_on_cran()
  skip_if_not_installed("cmdstanr")
  path <- tryCatch(cmdstanr::cmdstan_path(), error = function(e) NULL)
  if (is.null(path) || !dir.exists(path)) {
    skip("CmdStan installation unavailable")
  }
}

test_that("Tier 1 quadrature matches unreplicated Stan oracle (< 0.02 absolute)", {
  skip_without_cmdstan()
  stan_file <- test_path("stan", "unreplicated_discrim.stan")
  expect_true(file.exists(stan_file))

  cache_dir <- file.path(tempdir(), "sensBayes_test_unreplicated_stan")
  dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  old_mf <- Sys.getenv("MAKEFLAGS", unset = NA_character_)
  Sys.setenv(MAKEFLAGS = "-j2")
  on.exit({
    if (is.na(old_mf)) Sys.unsetenv("MAKEFLAGS") else Sys.setenv(MAKEFLAGS = old_mf)
  }, add = TRUE)

  mod <- cmdstanr::cmdstan_model(stan_file, dir = cache_dir, quiet = TRUE)
  coeffs_json <- jsonlite::fromJSON(
    system.file("extdata", "chebyshev_coeffs.json", package = "sensBayes"),
    simplifyVector = TRUE
  )

  for (cfg in list(list(proto = "triangle", k = 18L, n = 30L),
                   list(proto = "tetrad", k = 20L, n = 30L))) {
    spec <- coeffs_json$protocols[[cfg$proto]]
    stan_data <- list(
      k = cfg$k,
      n = cfg$n,
      proto_id = 3L,
      N_coeffs = length(spec$coeffs),
      coeffs = as.array(as.numeric(spec$coeffs)),
      dom_lo = as.numeric(spec$domain[1L]),
      dom_hi = as.numeric(spec$domain[2L]),
      p_guess = as.numeric(spec$p_guess),
      p_max = as.numeric(spec$p_max),
      tail_rate = as.numeric(spec$tail_rate),
      prior_scale = 1.5
    )
    fit_stan <- mod$sample(
      data = stan_data,
      chains = 4L,
      parallel_chains = 4L,
      iter_warmup = 1000L,
      iter_sampling = 5000L,
      adapt_delta = 0.95,
      seed = 42L,
      refresh = 0L,
      show_messages = FALSE
    )
    draws <- as.numeric(posterior::as_draws_df(fit_stan$draws("d_prime"))$d_prime)
    quad <- discrim_bayes(cfg$k, cfg$n, method = cfg$proto)

    expect_lt(abs(quad$mean - mean(draws)), 0.02, label = paste(cfg$proto, "mean vs Stan"))
    expect_lt(abs(quad$sd - stats::sd(draws)), 0.02, label = paste(cfg$proto, "sd vs Stan"))
  }
})

test_that("hierarchical_discrim converges and recovers truth on small and medium", {
  skip_without_cmdstan()
  tc_path <- test_path("fixtures", "test_cases.json")
  expect_true(file.exists(tc_path))
  tc <- jsonlite::fromJSON(tc_path, simplifyVector = TRUE)

  # Medium dataset (50 x 6): 4 x 2,000, adapt_delta = 0.95
  ds_med <- tc$hierarchical$triangle$medium
  fit_med <- hierarchical_discrim(
    correct = ds_med$k,
    total = ds_med$n,
    method = "triangle",
    panelist_id = ds_med$panelist_id,
    mu_prior = prior_half_normal(1.5),
    chains = 4L,
    iter_warmup = 1000L,
    iter_sampling = 2000L,
    parallel_chains = 4L,
    adapt_delta = 0.95,
    seed = 20264L
  )
  expect_s3_class(fit_med, "sensbayes_fit")
  expect_identical(fit_med$diagnostics$divergences, 0L)
  expect_identical(fit_med$diagnostics$num_divergent, 0L)
  expect_lt(fit_med$diagnostics$max_rhat, 1.01)

  s_med <- summary(fit_med, include_panelists = TRUE)
  expect_true(all(c("mu_dprime", "sigma_dprime", "dprime_pop", "dprime_panelist[0]") %in% rownames(s_med)))

  mu_true <- ds_med$ground_truth$mu_dprime
  sig_true <- ds_med$ground_truth$sigma_dprime
  expect_lt(abs(s_med["mu_dprime", "mean"] - mu_true), 3 * s_med["mu_dprime", "sd"])
  expect_lt(abs(s_med["sigma_dprime", "mean"] - sig_true), 3 * s_med["sigma_dprime", "sd"])

  expect_warning(p_floor <- prob_similar(fit_med, 0.5), "log\\(2\\)")
  expect_equal(p_floor, 0)
  expect_warning(p_above <- prob_different(fit_med, log(2)), "log\\(2\\)")
  expect_equal(p_above, 1)

  # Small dataset (20 x 4): 4 x 2,000, adapt_delta = 0.95
  ds_sm <- tc$hierarchical$triangle$small
  fit_sm <- hierarchical_discrim(
    correct = ds_sm$k,
    total = ds_sm$n,
    method = "triangle",
    panelist_id = ds_sm$panelist_id,
    chains = 4L,
    iter_warmup = 1000L,
    iter_sampling = 2000L,
    parallel_chains = 4L,
    adapt_delta = 0.95,
    seed = 20265L
  )
  expect_identical(fit_sm$diagnostics$divergences, 0L)
  expect_identical(fit_sm$diagnostics$num_divergent, 0L)
  expect_lt(fit_sm$diagnostics$max_rhat, 1.01)
  s_sm <- summary(fit_sm)
  expect_lt(abs(s_sm["mu_dprime", "mean"] - ds_sm$ground_truth$mu_dprime), 3 * s_sm["mu_dprime", "sd"])
})

test_that("hierarchical_discrim supports session_id random effect and unconstrained Normal mu_prior", {
  skip_without_cmdstan()
  tc <- jsonlite::fromJSON(test_path("fixtures", "test_cases.json"), simplifyVector = TRUE)
  ds_sess <- tc$hierarchical_with_session

  fit_sess <- hierarchical_discrim(
    correct = ds_sess$k,
    total = ds_sess$n,
    method = ds_sess$protocol,
    panelist_id = ds_sess$panelist_id,
    session_id = ds_sess$session_id,
    chains = 2L,
    iter_warmup = 300L,
    iter_sampling = 400L,
    parallel_chains = 2L,
    adapt_delta = 0.95,
    seed = 20266L
  )
  expect_identical(fit_sess$diagnostics$divergences, 0L)
  expect_identical(fit_sess$diagnostics$num_divergent, 0L)
  s_sess <- summary(fit_sess)
  expect_true("sigma_session" %in% rownames(s_sess))
  expect_gt(s_sess["sigma_session", "mean"], 0)

  # Unconstrained Normal mu_prior allows dprime_pop < log(2) without warning
  fit_null <- hierarchical_discrim(
    correct = c(1L, 2L, 1L, 2L, 1L, 2L, 1L, 1L, 2L, 1L),
    total = rep(4L, 10L),
    method = "triangle",
    panelist_id = seq_len(10L),
    mu_prior = prior_normal(0, 1.5),
    chains = 2L,
    iter_warmup = 300L,
    iter_sampling = 400L,
    parallel_chains = 2L,
    adapt_delta = 0.95,
    seed = 20267L
  )
  expect_identical(fit_null$diagnostics$divergences, 0L)
  expect_identical(fit_null$diagnostics$num_divergent, 0L)
  expect_no_warning(p_low <- prob_similar(fit_null, 0.5))
  expect_gt(p_low, 0.05)

  # Numeric group labels preserved in numeric order (1..10, not "1", "10", "2")
  expect_identical(fit_null$panelist_labels, as.character(seq_len(10L)))
  expect_identical(fit_sess$extra_labels$session, as.character(0L:2L))

  # Fractional and factor count inputs are rejected before integer coercion
  expect_error(hierarchical_discrim(c(1.5, 2, 3), c(4, 4, 4), method = "triangle"))
  expect_error(hierarchical_discrim(factor(c(1, 2, 3)), c(4, 4, 4), method = "triangle"))
})


test_that("chance-level data use the signed Normal default and report panelist MCSE", {
  skip_without_cmdstan()
  fit <- hierarchical_discrim(
    correct = rep(5L, 20L), total = rep(10L, 20L), method = "twoafc",
    panelist_id = sprintf("P%02d", 0:19),
    chains = 4L, parallel_chains = 4L, iter_warmup = 800L, iter_sampling = 800L,
    seed = 20261224L
  )

  expect_identical(fit$priors$mu_dprime, prior_normal(0, 1.5))
  expect_identical(discrim_bayes(5, 10)$priors$d_prime, prior_half_normal(1.5))
  expect_lt(fit$mean, 0.55)
  expect_no_warning(p_chance <- prob_similar(fit, log(2)))
  expect_gt(p_chance, 0.70)
  expect_warning(p_difference <- prob_different(fit, 0), "lower bound 0")
  expect_equal(p_difference, 1)
  posterior <- summary(fit, include_panelists = TRUE)
  expect_lt(posterior["sigma_dprime", "mean"], 0.50)
  expect_identical(posterior["dprime_panelist[P00]", "panelist_label"], "P00")
  expect_true(all(is.finite(unlist(
    posterior["dprime_panelist[P00]", c("mcse_mean", "mcse_sd")]
  ))))
  cat(sprintf("CHANCE FIXTURE stan: dprime_pop=%.5f, P(dprime_pop < log(2))=%.5f, sigma=%.5f\n",
              fit$mean, p_chance, posterior["sigma_dprime", "mean"]))
  expect_gte(fit$diagnostics$max_rhat_all, fit$diagnostics$max_rhat)
})


test_that("compiled models honor cache options and missing executables", {
  skip_without_cmdstan()
  cached <- sensBayes:::.get_compiled_hierarchical_model()
  expect_equal(cached$compile_sec, 0)
  cache_dir <- tempfile("sensbayes-stan-cache-")
  previous <- options(sensBayes.stan_cache_dir = cache_dir)
  tryCatch({
    alternate <- sensBayes:::.get_compiled_hierarchical_model()
    exe <- alternate$model$exe_file()
    expect_identical(dirname(normalizePath(exe)), normalizePath(cache_dir))
    expect_true(file.exists(exe))
    unlink(exe)
    rebuilt <- sensBayes:::.get_compiled_hierarchical_model()
    expect_true(file.exists(rebuilt$model$exe_file()))
  }, finally = {
    options(previous)
    unlink(cache_dir, recursive = TRUE)
  })
})


test_that("displayed panelist labels round trip in queries and plots", {
  first <- seq(0.9, 1.1, length.out = 50L)
  second <- seq(2.9, 3.1, length.out = 50L)
  for (labels in list(c("0", "1"), c("P00", "P10"))) {
    draws <- data.frame(dprime_pop = first, check.names = FALSE)
    draws[["dprime_panelist[1]"]] <- first
    draws[["dprime_panelist[2]"]] <- second
    fit <- structure(list(
      protocol = "twoafc", engine = "stan", is_hierarchical = TRUE,
      draws = draws, scalar_params = "dprime_pop", panelist_labels = labels
    ), class = "sensbayes_fit")
    displayed <- sprintf("dprime_panelist[%s]", labels)
    summary <- summary(fit, include_panelists = TRUE)
    expect_equal(summary[displayed, "mean"], c(1, 3))
    expect_equal(unname(hdi(fit, param = displayed[2L])),
                 sensBayes:::.hdi_from_samples(second))
    expect_equal(prob_similar(fit, delta = 2, param = displayed[1L]), 1)
    expect_equal(prob_similar(fit, delta = 2, param = displayed[2L]), 0)
    expect_equal(prob_different(fit, delta = 2, param = displayed[2L]), 1)
    if (requireNamespace("ggplot2", quietly = TRUE)) {
      figure <- plot(fit, param = displayed[2L])
      expect_equal(figure$layers[[3L]]$data$xintercept, 3)
    } else {
      draw <- function() {
        grDevices::pdf(NULL)
        on.exit(grDevices::dev.off())
        withVisible(plot(fit, param = displayed[2L]))
      }
      figure <- draw()
      expect_false(figure$visible)
      expect_identical(figure$value, fit)
    }
    expect_error(hdi(fit, param = "dprime_panelist[2]"), "Unknown parameter")
  }
})

test_that("undefined headline diagnostics do not hide finite failures", {
  table <- data.frame(
    rhat = c(Inf, NaN, 1.04),
    ess_bulk = c(NaN, 10, 500),
    ess_tail = c(Inf, 600, 500)
  )
  expect_warning(
    sensBayes:::.warn_headline_diagnostics(table, 0L, 2L),
    "R-hat is undefined.*max_rhat=1.040.*ESS is undefined.*below 200"
  )
  expect_true(is.na(sensBayes:::.safe_max_r(table$rhat)))
  expect_true(is.na(sensBayes:::.safe_min_r(table$ess_bulk)))
  expect_true(is.na(sensBayes:::.safe_min_r(table$ess_tail)))
})

test_that("a one-chain Stan fit reports undefined R-hat", {
  skip_without_cmdstan()
  expect_warning(
    fit <- hierarchical_discrim(
      c(6L, 7L, 8L), rep(10L, 3L), method = "twoafc", chains = 1L,
      iter_warmup = 150L, iter_sampling = 100L, seed = 137L
    ),
    "headline R-hat is undefined"
  )
  expect_true(is.na(fit$diagnostics$max_rhat))
  expect_identical(fit$panelist_labels, c("0", "1", "2"))
  expect_true(all(is.na(fit$diagnostics$summary_table$rhat)))
})

test_that("numeric group IDs keep distinct displayed labels", {
  values <- c(1, 1 + .Machine$double.eps, 1)
  expect_length(unique(as.character(values)), 1L)
  groups <- sensBayes:::.encode_group_r(values, length(values), "panelist_id")
  expect_identical(groups$idx, c(1L, 2L, 1L))
  expect_length(unique(groups$labels), 2L)
  expect_equal(as.numeric(groups$labels), unique(values), tolerance = 0)
})
