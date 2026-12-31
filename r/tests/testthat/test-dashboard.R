dashboard_test_env <- function() {
  env <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes", mustWork = TRUE),
             envir = env)
  env
}

dashboard_open_device <- function(width = 7, height = 7) {
  path <- NULL
  if (isTRUE(capabilities("cairo"))) {
    path <- tempfile(fileext = ".pdf")
    grDevices::cairo_pdf(path, width = width, height = height)
  } else if (isTRUE(capabilities("png"))) {
    path <- tempfile(fileext = ".png")
    grDevices::png(path, width = round(width * 96), height = round(height * 96), res = 96)
  } else {
    grDevices::pdf(NULL, width = width, height = height)
  }
  list(device = grDevices::dev.cur(), path = path)
}

dashboard_close_device <- function(dev) {
  if (!is.null(dev$device) && dev$device %in% grDevices::dev.list()) {
    grDevices::dev.off(dev$device)
  }
  if (!is.null(dev$path) && file.exists(dev$path)) unlink(dev$path)
}

dashboard_test_fit <- function() {
  pop <- seq(0.75, 1.25, length.out = 40L)
  draws <- data.frame(dprime_pop = pop)
  draws[["dprime_panelist[1]"]] <- pop
  draws[["dprime_panelist[2]"]] <- pop + 1
  structure(list(protocol = "triangle", engine = "stan", is_hierarchical = TRUE,
    mean = mean(pop), draws = draws, scalar_params = "dprime_pop", panelist_labels = c("01", "NA"),
    default_hdi_prob = 0.95, diagnostics = list(summary_table = data.frame(),
      num_divergent = 0L, max_rhat = 1.01, min_ess_bulk = 18, min_ess_tail = 19)),
    class = "sensbayes_fit")
}

test_that("dashboard scripts are packaged and parse", {
  dir <- system.file("shiny", package = "sensBayes", mustWork = TRUE)
  for (file in c("app.R", "helpers.R")) {
    expect_no_error(parse(file.path(dir, file), encoding = "UTF-8"))
  }
})

test_that("launcher gives installation guidance and defaults to loopback", {
  fn <- run_app
  scope <- new.env(parent = environment(fn))
  scope$requireNamespace <- function(package, ...) package != "shiny"
  environment(fn) <- scope
  expect_error(fn(), "install.packages", fixed = TRUE)

  expect_identical(formals(run_app)$host, "127.0.0.1")
  # Mock Shiny even when it is installed, so this does not open a socket.
  if (requireNamespace("shiny", quietly = TRUE)) {
    local_mocked_bindings(runApp = function(appDir, port, host, launch.browser, ...) {
      list(appDir = appDir, port = port, host = host, launch.browser = launch.browser)
    }, .package = "shiny")
    old <- options(shiny.host = "0.0.0.0")
    result <- tryCatch(withVisible(run_app(port = 9200L, launch.browser = FALSE)),
                       finally = options(old))
    expect_false(result$visible)
    expect_identical(result$value$host, "127.0.0.1")
    expect_identical(result$value$port, 9200L)
    expect_true(dir.exists(result$value$appDir))
  }
})

test_that("bundled data and effective prior overlays are deterministic", {
  h <- dashboard_test_env()
  data <- h$dashboard_datasets()
  expect_equal(vapply(data, function(x) nrow(x$data), integer(1)), c(
    moderate_difference = 15L, chance_level = 12L, high_heterogeneity = 32L))
  expect_identical(vapply(data, function(x) x$method, character(1)), c(
    moderate_difference = "triangle", chance_level = "twoafc", high_heterogeneity = "tetrad"))
  for (entry in data) {
    frame <- entry$data
    groups <- intersect("session_id", names(frame))
    expect_identical(h$dashboard_parse_hierarchical_csv(h$dashboard_csv_text(frame), groups), frame)
  }
  x <- seq(0, 8, length.out = 4001)
  priors <- list(prior_normal(1e20, 1e10), prior_half_normal(),
                 prior_truncated_normal(1.5, 0.75, 0), prior_uniform(0, 8))
  for (prior in priors) {
    y <- h$dashboard_prior_density(x, prior, c(0, 8))
    expect_equal(sum(y * h$dashboard_trapezoid(x)), 1, tolerance = 1e-6)
  }
  extreme <- h$dashboard_prior_density(c(0, 8), priors[[1]], c(0, 8))
  expect_equal(extreme[2] / extreme[1], exp(8), tolerance = 1e-12)
  for (prior in h$dashboard_presets()) {
    expect_no_warning(discrim_bayes(18, 30, dprime_prior = prior))
  }
})

test_that("2D joint marginals agree at the fit quadrature nodes", {
  h <- dashboard_test_env()
  methods <- list(
    anota = list(hits = 31, n_a = 100, false_alarms = 64, n_not_a = 110),
    samediff = list(data = c(0, 250, 1, 310)),
    twoac = list(data = c(110, 9, 160))
  )
  for (method in names(methods)) {
    d_prior <- if (method == "samediff") prior_half_normal() else prior_normal()
    tau_prior <- if (method == "anota") prior_normal(0, 1.5) else prior_half_normal()
    fit <- do.call(discrim_bayes, c(list(method = method, dprime_prior = d_prior,
                                        tau_prior = tau_prior), methods[[method]]))
    surface <- h$dashboard_2d_joint_surface(fit, d_prior, tau_prior, zoom = FALSE, points = 401L)
    marginal <- as.numeric(surface$density %*% h$dashboard_trapezoid(surface$tau))
    expect_equal(sum(marginal * h$dashboard_trapezoid(surface$d)), 1, tolerance = 1e-12)
    expect_lt(max(abs(marginal[match(fit$d_grid, surface$d)] - fit$d_pdf)), 5e-4)
  }
})

dashboard_test_assurance <- function() {
  list(method = "triangle", criterion = "difference", design_prior = 1.5,
       analysis_prior = prior_half_normal(), n_min = 10L, n_max = 15L,
       target_assurance = 0.6, delta = 0.5, prob_threshold = 0.8,
       max_hdi_width = 1.2, hdi_prob = 0.95)
}

test_that("assurance matches Python probability, first n and acceptance range", {
  skip_on_cran()
  h <- dashboard_test_env()
  # Python sensbayes.assurance(method="triangle", n_min=10, n_max=15, ...)
  expected <- data.frame(
    value = c(0.6235411043450483, 0.607059813920102, 0.6070598139201022,
              0.7915964575820713, 0.2084035424179288, 0.2475013112655942),
    n = c(14L, 10L, 10L, 10L, 10L, 14L),
    reached = c(TRUE, TRUE, TRUE, TRUE, FALSE, FALSE),
    lo = c(7L, 0L, 0L, 6L, 0L, 0L), hi = c(14L, 5L, 5L, 10L, 5L, 8L)
  )
  i <- 0L
  for (design in list(1.5, prior_uniform(0, 8))) {
    for (criterion in c("difference", "similarity", "hdi_width")) {
      i <- i + 1L
      opts <- dashboard_test_assurance()
      opts$design_prior <- design
      opts$criterion <- criterion
      if (criterion == "similarity") {
        opts$delta <- 1.5
        opts$prob_threshold <- 0.7
      }
      if (criterion == "hdi_width") opts$max_hdi_width <- 2.5
      result <- do.call(h$dashboard_assurance_scan, opts)
      expect_equal(result$assurance, expected$value[i], tolerance = 1e-8)
      expect_identical(result$sample_size, expected$n[i])
      expect_identical(result$reached_target, expected$reached[i])
      expect_equal(result$critical_k_range, c(expected$lo[i], expected$hi[i]))
    }
  }
  opts <- dashboard_test_assurance()
  opts$criterion <- "hdi_width"
  opts$n_min <- opts$n_max <- 100L
  disconnected <- do.call(h$dashboard_assurance_scan, opts)
  expect_true(disconnected$disconnected)
  expect_null(disconnected$critical_k_range)
  expect_equal(disconnected$assurance, 0.6735154664294271, tolerance = 1e-8)
  opts$max_hdi_width <- 0.001
  empty <- do.call(h$dashboard_assurance_scan, opts)
  expect_false(empty$disconnected)
  expect_false(empty$reached_target)
  expect_null(empty$critical_k_range)
  expect_equal(empty$assurance, 0)
})

test_that("strict capped CSV preserves IDs and sanitizes spreadsheet cells", {
  h <- dashboard_test_env()
  text <- "\ufeffcorrect,total,panelist_id,session_id\n1,2,01,NA\n2,2,1,NA\n1,2,NA,NA"
  expect_identical(h$dashboard_parse_hierarchical_csv(text)$panelist_id, c("01", "1", "NA"))
  expect_error(h$dashboard_parse_hierarchical_csv(text, "session_id"), "session_id")
  expect_error(h$dashboard_parse_hierarchical_csv("correct,total,total\n1,2,2\n1,2,2"), "unique")
  expect_error(h$dashboard_parse_hierarchical_csv("correct,total\n1,2147483648\n0,2"), "2147483647")
  expect_error(h$dashboard_parse_hierarchical_csv("correct,total\n1e0,2\n0,2"), "integers")
  expect_error(h$dashboard_parse_hierarchical_csv("correct,total\n2,1\n0,2"), "correct")
  expect_error(h$dashboard_parse_hierarchical_csv(paste0("correct,total\n", strrep("1,2\n", 2001))), "2000")
  expect_error(h$dashboard_parse_hierarchical_csv(strrep("x", 1000001)), "1 MB")
  data <- h$dashboard_sanitize_csv(data.frame(
    check.names = FALSE, "=name" = c("=1", " +2", "\t@3", "NA"), value = c(-1, 1:3)))
  expect_identical(names(data), c("'=name", "value"))
  expect_identical(data[[1]], c("'=1", "' +2", "'\t@3", "NA"))
  expect_identical(data$value, c(-1, 1:3))
})

test_that("Tab 1-4 snippets rerun and hierarchical CSV is quoted as data", {
  h <- dashboard_test_env()
  execute <- function(code) {
    env <- new.env(parent = globalenv())
    eval(parse(text = code), envir = env)
    env
  }
  options <- list(correct = 18L, total = 30L, dprime_prior = prior_half_normal())
  result <- execute(h$dashboard_tier1_code(options))$fit
  expect_equal(result$mean, do.call(discrim_bayes, options)$mean)
  options <- list(method = "twoac", data = c(2L, 2L, 6L), tau_prior = prior_half_normal())
  result <- execute(h$dashboard_tier1_code(options))$fit
  expect_equal(result$mean, do.call(discrim_bayes, options)$mean)
  options <- list(methods = c("triangle", "twoafc"), true_d = 1.5, n = 20L,
                  prior = prior_half_normal(), hdi_prob = 0.95)
  result <- execute(h$dashboard_compare_code("Protocol efficiency", options))$fits
  expect_equal(vapply(result, function(x) x$mean, numeric(1)),
               vapply(do.call(h$dashboard_efficiency, options), function(x) x$mean, numeric(1)))
  options <- list(correct = 9L, total = 20L, presets = list(Prior = prior_half_normal()))
  result <- execute(h$dashboard_compare_code("Prior sensitivity", options))$fits
  expect_equal(result$Prior$mean, discrim_bayes(9, 20)$mean)
  options <- dashboard_test_assurance()
  result <- execute(h$dashboard_assurance_code(options))$curve
  expect_equal(result, do.call(h$dashboard_assurance_curve, options))
  text <- 'correct,total,panelist_id\n1,2,"a,b"\n1,3,=NA\n'
  code <- h$dashboard_hierarchical_code(text, character(), list(mu_prior = prior_normal(0, 1.5)))
  expr <- parse(text = code)
  expect_identical(as.list(expr[[2]][[3]])$text, text)
})

test_that("forest, contour and comparison plots support ggplot and base R", {
  h <- dashboard_test_env()
  table <- summary(dashboard_test_fit(), include_panelists = TRUE)
  surface <- list(d = 1:3, tau = 1:3, density = matrix((1:9) / 9, 3L))
  curves <- data.frame(x = 1:3, y = 1:3 / 3, series = "Triangle")
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    expect_s3_class(h$dashboard_plot_forest(table), "ggplot")
    expect_s3_class(h$dashboard_plot_contour(surface), "ggplot")
    expect_s3_class(h$dashboard_plot_series(curves, "d′", "Density"), "ggplot")
  }
  h$requireNamespace <- function(...) FALSE
  expect_identical(h$dashboard_plot_forest(table)$panelist_label, c("01", "NA"))
  expect_identical(h$dashboard_plot_contour(surface), surface)
  expect_identical(h$dashboard_plot_series(curves, "d′", "Density"), curves)
})

test_that("Shiny reacts to inputs and freezes the completed hierarchical fit", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE),
             envir = app)
  app$dashboard_cmdstan_status <- function() list(available = TRUE, message = "Mock Stan")
  calls <- list()
  local_mocked_bindings(hierarchical_discrim = function(...) {
    calls[[length(calls) + 1L]] <<- list(...)
    dashboard_test_fit()
  }, .package = "sensBayes")
  shiny::testServer(app$server, {
    session$setInputs(
      one_method = "triangle", one_n = 30, one_k = 18, one_prior_family = "HalfNormal",
      one_prior_scale = 1.5, one_rope = 0.5, one_hdi = 0.95, one_overlay = TRUE,
      two_method = "anota", two_na = 20, two_nb = 20, two_hits = 16, two_fa = 3,
      two_d_family = "Normal", two_d_loc = 0, two_d_scale = 1.5,
      two_t_family = "Normal", two_t_loc = 0, two_t_scale = 1.5,
      two_rope = 0.5, two_hdi = 0.95,
      compare_mode = "Prior sensitivity", compare_method = "triangle", compare_n = 30,
      compare_k = 18, compare_presets = "HalfNormal(1.5)", compare_hdi = 0.95, compare_rope = 0.5,
      assurance_method = "triangle", assurance_criterion = "difference",
      assurance_design = "Point d′", assurance_point = 1.5,
      assurance_prior_family = "HalfNormal", assurance_prior_scale = 1.5,
      assurance_min = 10, assurance_max = 12, assurance_target = 0.8,
      assurance_rope = 0.5, assurance_threshold = 0.95,
      assurance_width = 1.2, assurance_hdi = 0.95,
      tier2_dataset = "moderate_difference", tier2_method = "triangle", tier2_mu = "Normal",
      tier2_chains = 4, tier2_warmup = 100, tier2_draws = 100, tier2_seed = 42
    )
    expect_gt(one()$value$fit$mean, 0)
    expect_match(output$one_summary$html, "Other priors", fixed = TRUE)
    expect_identical(one_preset(), "")
    session$setInputs(one_preset_all = 1)
    expect_identical(one_preset(), "all")
    session$setInputs(one_n = 10, one_k = 10, one_rope = 1, one_overlay = FALSE)
    expect_identical(one_preset(), "all")
    expect_match(output$one_takeaway, "Every answer was correct", fixed = TRUE)
    expect_match(output$one_summary$html, "d′ 1.81 to 4.59", fixed = TRUE)
    session$setInputs(one_hdi = .9)
    expect_identical(one_preset(), "")
    expect_match(output$one_summary$html, "90% interval", fixed = TRUE)
    session$setInputs(one_n = 30, one_k = 18, one_rope = .5, one_hdi = .95)
    session$setInputs(one_n = NA_real_)
    expect_equal(input$one_k, 18)
    session$setInputs(one_n = 12)
    expect_equal(input$one_k, 18)
    expect_null(one()$value)
    expect_match(output$one_messages$html, "Correct")
    session$setInputs(one_n = 30)
    expect_gt(length(two()$value$surface$density), 0L)
    expect_match(output$two_summary$html, "Chance d′ &lt; δ", fixed = TRUE)
    expect_match(output$two_summary$html, "τ SD", fixed = TRUE)
    expect_length(comparison()$value$fits, 1L)
    expect_match(output$compare_caption, "Across these priors", fixed = TRUE)
    session$setInputs(compare_mode = "Protocol efficiency", compare_methods = c("triangle", "tetrad"),
      compare_true_d = 1.5, compare_eff_n = 30,
      compare_prior_family = "HalfNormal", compare_prior_scale = 1.5)
    expect_match(output$compare_caption, "(Triangle|Tetrad) gives the narrowest interval")
    expect_match(output$compare_summary, "Chance d′ &gt; δ", fixed = TRUE)
    expect_equal(nrow(assurance_state()$curve$table), 111L)
    expect_identical(output$assurance_status,
      "Bayesian needs 99 trials vs. 76 Frequentist (23 more) to hold 80% through 120.")
    session$setInputs(assurance_max = 120L, assurance_min = 10L)
    expect_false(grepl("Inputs changed", output$assurance_messages$html, fixed = TRUE))
    session$setInputs(assurance_max = 12, assurance_run = 1)
    expect_equal(nrow(assurance_state()$curve$table), 3L)
    expect_identical(output$assurance_plot$alt, output$assurance_status)
    session$setInputs(assurance_max = 8, assurance_run = 2)
    alerts <- output$assurance_messages$html
    expect_match(alerts, 'alert-danger" role="status">Maximum n', fixed = TRUE)
    expect_match(alerts, 'alert-warning" role="status">Inputs changed.', fixed = TRUE)
    session$setInputs(assurance_max = 12, assurance_width = NA_real_, assurance_run = 3)
    expect_equal(assurance_state()$options$max_hdi_width, 1.2)
    expect_length(assurance_notice()$messages, 0L)
    session$setInputs(assurance_criterion = "hdi_width", assurance_rope = NA_real_,
                      assurance_threshold = NA_real_, assurance_width = 1.2, assurance_run = 4)
    expect_identical(assurance_state()$options$criterion, "hdi_width")
    expect_equal(assurance_state()$options$delta, 0.5)
    expect_equal(assurance_state()$options$prob_threshold, 0.95)
    expect_length(assurance_notice()$messages, 0L)
    session$setInputs(assurance_criterion = "difference", assurance_rope = .5,
                      assurance_threshold = .95, assurance_width = NA_real_,
                      assurance_hdi = NA_real_, assurance_run = 5)
    expect_identical(assurance_state()$options$criterion, "difference")
    expect_equal(assurance_state()$options$hdi_prob, 0.95)
    expect_length(assurance_notice()$messages, 0L)
    session$setInputs(one_prior_family = "Uniform", one_prior_lo = 9, one_prior_hi = 10)
    expect_null(one()$value)
    expect_match(output$one_messages$html, "empty intersection")
    expect_null(tier2_fit())
    session$setInputs(tier2_chains = 2.5, tier2_run = 1)
    expect_length(calls, 0L)
    expect_match(output$tier2_messages$html, "Chains must be a whole number")
    session$setInputs(tier2_chains = 4, tier2_draws = 5001, tier2_run = 2)
    expect_length(calls, 0L)
    expect_match(output$tier2_messages$html, "Draws must be a whole number")
    session$setInputs(tier2_draws = 100, tier2_run = 3)
    expect_length(calls, 1L)
    expect_equal(tier2_fit()$settings$options$mu_prior, prior_normal(0, 1.5))
    frozen <- output$tier2_code
    session$setInputs(tier2_dataset = "chance_level", tier2_method = "twoafc")
    expect_length(calls, 1L)
    expect_match(output$tier2_messages$html, "Inputs changed")
    expect_identical(output$tier2_code, frozen)
    file <- tempfile(fileext = ".csv")
    upload <- "correct,total,panelist_id\n1,2,A\n1,2,B"
    writeLines(upload, file)
    session$setInputs(tier2_dataset = "upload", tier2_csv_source = "file",
      tier2_upload = data.frame(size = file.info(file)$size, datapath = file))
    expect_identical(tier2_data()$value$panelist_id, c("A", "B"))
    expect_false(grepl("disabled", output$tier2_run_ui$html, fixed = TRUE))
    session$setInputs(tier2_csv_source = "paste", tier2_paste = "")
    expect_null(tier2_data()$value)
    expect_match(output$tier2_run_ui$html, "disabled", fixed = TRUE)
    session$setInputs(tier2_paste = "correct,total,panelist_id\n2,3,01\n2,4,NA")
    expect_identical(tier2_data()$value$panelist_id, c("01", "NA"))
    expect_false(grepl("disabled", output$tier2_run_ui$html, fixed = TRUE))
    session$setInputs(tier2_dataset = "chance_level")
    expect_equal(nrow(tier2_data()$value), 12)
    unlink(file)
  })
})

test_that("invalid assurance inputs fail before an empty HDI cutoff", {
  h <- dashboard_test_env()
  opts <- dashboard_test_assurance()
  opts$criterion <- "hdi_width"
  opts$max_hdi_width <- 0.001
  for (design in list(-1, Inf, prior_uniform(9, 10))) {
    opts$design_prior <- design
    expect_error(do.call(h$dashboard_assurance_scan, opts), "nonnegative|empty support")
  }
  opts$design_prior <- 1.5
  for (setting in list(list(delta = 0), list(delta = -1), list(hdi_prob = NaN),
                       list(prob_threshold = 1), list(max_hdi_width = 0),
                       list(n_max = 501), list(n_min = 1.5))) {
    expect_error(do.call(h$dashboard_assurance_scan, utils::modifyList(opts, setting)),
                 "sample-size range")
  }
  expect_error(do.call(h$dashboard_assurance_scan,
    utils::modifyList(opts, list(target_assurance = 1))), "assurance target")
  expect_error(h$dashboard_assurance_at_n(10, "triangle", "hdi_width",
    prior_uniform(9, 10), opts$analysis_prior, 0.5, 0.95, 0.001, 0.95), "empty support")
})

test_that("plots resolve narrow prior and small-tau peaks inside display bounds", {
  h <- dashboard_test_env()
  prior <- prior_normal(1.01, 0.001)
  fit <- discrim_bayes(18, 30, dprime_prior = prior)
  overlay <- h$dashboard_prior_overlay(fit$integration_bounds$d_prime, prior)
  expect_equal(overlay$x[which.max(overlay$density)], 1.01)
  expect_equal(max(overlay$density), 1 / (0.001 * sqrt(2 * pi)), tolerance = 1e-8)
  expect_equal(sum(overlay$density * h$dashboard_trapezoid(overlay$x)), 1,
               tolerance = 5e-5)

  # Check the base graphics viewport includes both peaks, even for diffuse fits.
  h$requireNamespace <- function(...) FALSE
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  base <- h$dashboard_plot_posterior(discrim_bayes(18, 30), 0.5, 0.95, prior)
  expect_gt(base$ylim[2], max(overlay$density))
  expect_gte(graphics::par("usr")[4], base$ylim[2])

  fit <- discrim_bayes(method = "twoac", data = c(4000, 1, 9000))
  surface <- h$dashboard_2d_joint_surface(fit, prior_half_normal(), prior_half_normal(2))
  expect_lt(diff(range(surface$tau)), 9 * fit$tau_summary$sd)
  expect_lt(max(diff(surface$tau)), fit$tau_summary$sd / 10)
  marginal <- as.numeric(surface$density %*% h$dashboard_trapezoid(surface$tau))
  weights <- h$dashboard_trapezoid(surface$d)
  expected <- stats::approx(fit$d_grid, fit$d_pdf, xout = surface$d, rule = 2)$y
  expected <- expected / sum(expected * weights)
  expect_equal(sum(marginal * weights), 1, tolerance = 1e-12)
  expect_lt(sum(abs(marginal - expected) * weights), 0.015)
})

test_that("steep left and right boundary priors preserve plotted area", {
  h <- dashboard_test_env()
  for (loc in c(-100, 108)) {
    prior <- prior_truncated_normal(loc, 0.01, 0, 8)
    overlay <- h$dashboard_prior_overlay(c(0, 8), prior)
    expect_equal(overlay$x[which.max(overlay$density)], if (loc < 0) 0 else 8)
    area <- sum(overlay$density * h$dashboard_trapezoid(overlay$x))
    expect_lt(abs(area - 1), 0.01)
  }
})

test_that("CRLF CSV records retain protected cells but reject line breaks in IDs", {
  h <- dashboard_test_env()
  for (group in c("panelist_id", "session_id", "batch_id", "product_pair")) {
    for (newline in c("\r", "\n", "\r\n")) {
      text <- paste0('correct,total,', group, '\r\n1,2,"P', newline, '1"\r\n1,3,P2\r\n')
      expect_error(h$dashboard_parse_hierarchical_csv(text), paste(group, "cannot contain line breaks"))
    }
  }
  cells <- c("=1", "+1", "-1", "@1", "\t1", "\r1", "\n1", " =1", "safe")
  data <- data.frame(correct = 1L, total = 2L, comment = cells)
  file <- tempfile(fileext = ".csv")
  on.exit(unlink(file))
  utils::write.csv(h$dashboard_sanitize_csv(data), file, row.names = FALSE, eol = "\r\n")
  text <- rawToChar(readBin(file, "raw", n = file.info(file)$size))
  expect_match(text, "\r\n", fixed = TRUE)
  restored <- h$dashboard_parse_hierarchical_csv(text)
  expect_true(all(startsWith(restored$comment[1:8], "'")))
  expect_identical(restored$comment[9], "safe")
})

test_that("Shiny fits retain output when density is unavailable", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE),
             envir = app)
  app$dashboard_cmdstan_status <- function() list(available = TRUE, message = "Mock Stan")
  notices <- app$dashboard_capture(function() {
    for (i in 1:20) warning("one repeated warning")
  })
  expect_identical(notices$messages, "one repeated warning")
  variants <- list(1, c(1, 1), c(Inf, NaN))
  call <- 0L
  local_mocked_bindings(hierarchical_discrim = function(...) {
    call <<- call + 1L
    fit <- dashboard_test_fit()
    values <- variants[[call]]
    fit$draws <- fit$draws[seq_along(values), , drop = FALSE]
    fit$draws$dprime_pop <- values
    fit$diagnostics$max_rhat <- 1.0042
    fit
  }, .package = "sensBayes")
  shiny::testServer(app$server, {
    session$setInputs(tier2_dataset = "moderate_difference", tier2_method = "triangle",
      tier2_mu = "Normal", tier2_chains = 4, tier2_warmup = 100, tier2_draws = 100, tier2_seed = 42)
    for (i in seq_along(variants)) {
      session$setInputs(tier2_run = i)
      expect_equal(call, i)
      expect_match(output$tier2_diagnostics, "1.0042", fixed = TRUE)
      expect_match(output$tier2_summary, "dprime_pop", fixed = TRUE)
      expect_match(output$tier2_code, "hierarchical_discrim", fixed = TRUE)
      expect_true(file.exists(output$tier2_csv))
      expect_error(output$tier2_posterior, "finite, varying draws")
    }
  })
})

test_that("Tier 1 snippets reproduce ROPE probabilities", {
  h <- dashboard_test_env()
  delta <- 0.83
  for (opts in list(list(correct = 18, total = 30),
                    list(method = "twoac", data = c(12, 3, 13)))) {
    env <- new.env()
    eval(parse(text = h$dashboard_tier1_code(opts, delta)), env)
    fit <- do.call(discrim_bayes, opts)
    expect_equal(env$delta, delta)
    expect_equal(unname(env$probabilities),
                 c(prob_different(fit, delta), prob_similar(fit, delta)))
  }
  options <- list(correct = 18L, total = 30L, hdi_prob = 0.91,
                  presets = list(Default = prior_half_normal()))
  env <- new.env()
  eval(parse(text = h$dashboard_compare_code("Prior sensitivity", options, delta)), env)
  expect_equal(env$comparison, h$dashboard_compare_table(env$fits, delta, 0.91))
})

test_that("exact frequentist inference matches pinned sensR 1.5-5 fixtures", {
  h <- dashboard_test_env()
  fixtures <- list(
    triangle = c(3.12858498149695, 2.04854674880186, 4.32892994725789, 2.09016058934568e-07, 0.999996275120532),
    tetrad = c(2.09459007386623, 1.4105239339364, 2.80822990029956, 2.09016058934568e-07, 0.999874128544528),
    twoafc = c(1.19023216289999, 0.411015275147244, 2.01469761847789, 0.000715453177690508, 0.759411364289969),
    threeafc = c(1.65241292197652, 0.933629222898761, 2.41886413736109, 2.09016058934568e-07, 0.984961074242926),
    duotrio = c(2.3548600648215, 1.20539758451901, 3.57482511138046, 0.000715453177690508, 0.996734378074633),
    hexad = c(2.5720109728584, 1.97380376059348, 3.22480545750442, 3.24154016020001e-19, 0.999999999886941)
  )
  for (method in names(fixtures)) {
    result <- unlist(h$dashboard_frequentist_1d(24, 30, method), use.names = FALSE)
    expect_lte(max(abs(result[1:3] - fixtures[[method]][1:3])), 1e-6)
    expect_lte(max(abs(result[4:5] - fixtures[[method]][4:5])), 1e-10)
    p <- 1 - .Machine$double.eps / 2
    d <- h$dashboard_psi_inv(p, method)
    expect_true(is.finite(d) && d > 8)
    expect_equal(log1m_psi(d, method), log1p(-p), tolerance = 1e-10)
  }
  tail <- h$dashboard_frequentist_1d(9999, 10000, delta = 15)
  expect_true(is.finite(tail$upper) && tail$upper > 8)
  expect_equal(tail$p_sim, pbinom(9999, 10000, psi(15, "triangle")), tolerance = 1e-12)
  expect_equal(h$dashboard_frequentist_1d(4, 5, "twoafc", delta = 100)$p_sim, 0)
  expect_equal(h$dashboard_frequentist_1d(5, 5, "twoafc", delta = 100)$p_sim, 1)
  for (d in c(0, -1, Inf, NaN)) {
    expect_error(h$dashboard_frequentist_1d(1, 3, delta = d), "finite")
  }
  expect_error(h$dashboard_frequentist_1d(1, 0), "number of trials")
  expect_error(h$dashboard_frequentist_1d(1.5, 3), "Correct")
  expect_error(h$dashboard_frequentist_1d(1, 3, conf_level = 1), "interval level")
})

test_that("Compare presets and decimal ties display exactly as in Python", {
  h <- dashboard_test_env()
  expected <- list(
    "Small panel" = c("p = 0.28", "0.88", "0.00 to 1.94", "p = 0.50",
      "30%", "0.75", "0.00 to 1.55", "70%", "15% to 35%"),
    "Clear difference" = c("p < 0.001", "3.13", "2.05 to 4.33", "p ≈ 1",
      ">99.9%", "2.84", "1.91 to 3.78", "<0.1%", "99.7% to >99.9%"),
    "Large panel" = c("p = 0.0031", "0.69", "0.36 to 0.92", "p = 0.0031",
      "0.2%", "0.64", "0.31 to 0.93", "99.8%", "0.1% to 0.2%"),
    "All correct" = c("p < 0.001", "∞", "2.46 to ∞", "p ≈ 1",
      "99.8%", "3.47", "1.82 to 5.21", "0.2%", "89% to >99.9% (d′ 1.81 to 4.59)"),
    "Below chance" = c("p ≈ 1", "0.00", "0.00 to 0.00", "p = 0.0023",
      "3%", "0.38", "0.00 to 0.93", "97%", "2% to 4%")
  )
  expect_identical(names(h$dashboard_compare_presets()), names(expected))
  for (name in names(expected)) {
    counts <- h$dashboard_compare_presets()[[name]]
    freq <- h$dashboard_frequentist_1d(counts[1L], counts[2L])
    fit <- discrim_bayes(counts[1L], counts[2L])
    band <- hdi(fit)
    actual <- c(h$dashboard_fmt_p(freq$p_diff), h$dashboard_fmt_d(freq$d_prime),
      h$dashboard_fmt_interval(freq$lower, freq$upper), h$dashboard_fmt_p(freq$p_sim),
      h$dashboard_fmt_pct(prob_different(fit, 1)), h$dashboard_fmt_d(fit$mean),
      h$dashboard_fmt_interval(band[1L], band[2L]), h$dashboard_fmt_pct(prob_similar(fit, 1)),
      h$dashboard_prior_sensitivity_range(counts[1L], counts[2L], "triangle", 1))
    expect_identical(actual, expected[[name]])
  }
  expect_identical(h$dashboard_fmt_pct(0.0005), "0.1%")
  expect_identical(h$dashboard_fmt_p(0.125), "p = 0.13")
  expect_identical(h$dashboard_fmt_p(0.00996), "p = 0.010")
  expect_identical(h$dashboard_fmt_p(0.996), "p ≈ 1")
  expect_identical(h$dashboard_fmt_d(1.005), "1.01")
  expect_identical(h$dashboard_fmt_d(-1.005), "-1.01")
  expect_identical(vapply(c(.95, .995, .999), h$dashboard_fmt_level, character(1)),
                   c("95%", "99.5%", "99.9%"))
})

test_that("takeaways match the planned copy and stay within 30 words", {
  h <- dashboard_test_env()
  cases <- list(
    list(30, 0.01, 2.0, Inf, 0.99,
         "Every answer was correct, so the standard estimate is infinite. The Bayesian one is finite, but the prior largely sets its size."),
    list(12, 0.5, 0.0, 0.0, 0.03,
         "This result is worse than guessing. The standard interval collapses to zero, which looks like certainty. The Bayesian 99.5% interval still reaches 0.93."),
    list(12, 0.02, 0.1, 2.0, 0.97,
         "Both point to a difference, and it is very likely big enough to matter."),
    list(12, 0.02, 0.1, 2.0, 0.02,
         "Significant, but the chance it is too small to matter is 98%."),
    list(12, 0.02, 0.1, 2.0, 0.42,
         "There is a difference. The chance it is big enough to matter is 42%."),
    list(12, 0.2, 0.1, 2.0, 0.02,
         "Not significant, and the chance any difference is too small to matter is 98%."),
    list(12, 0.2, 0.1, 2.0, 0.97,
         "Not significant, but the prior and data together favour a difference. Check the prior."),
    list(12, 0.2, 0.1, 2.0, 0.08,
         "Not significant does not mean the products are the same. The chance of a difference that matters is still 8%.")

  )
  for (case in cases) {
    freq <- list(p_diff = case[[2L]], lower = case[[3L]], upper = case[[4L]])
    actual <- h$dashboard_compare_takeaway(case[[1L]], 30, freq, case[[5L]], 0.93, .995)
    expect_identical(actual, case[[6L]])
    expect_lte(length(strsplit(actual, " ", fixed = TRUE)[[1L]]), 30L)
    expect_false(grepl("a 8%", actual, fixed = TRUE))
  }
  expect_identical(h$dashboard_two_takeaway("anota", .5, .08), "The chance d′ exceeds 0.50 is 8%.")
  expect_identical(h$dashboard_two_takeaway("samediff", .5, .08),
                   "The chance the difference is big enough to matter is 8%.")
  expect_identical(h$dashboard_prior_takeaway(c(.16, .16)),
                   "Across these priors, the chance of a difference that matters is 16%.")
  expect_identical(h$dashboard_prior_takeaway(c(.08, .16)),
                   "Across these priors, the chance of a difference that matters runs from 8% to 16%.")
  expect_identical(h$dashboard_protocol_takeaway("Triangle", 1),
                   "At a true d′ of 1.00, Triangle gives the narrowest interval.")
  curve <- h$dashboard_assurance_curve("twoafc", "difference", 1.19, prior_half_normal(1.5),
    n_min = 1, n_max = 1, target_assurance = .8, delta = .5, prob_threshold = .8,
    max_hdi_width = 1.2, hdi_prob = .95)
  expect_equal(curve$assurance, .799954, tolerance = 1e-6)
  expect_identical(h$dashboard_sample_size_takeaway(1, curve$assurance, .8, FALSE),
                   "At 1 trials, the chance of success is just below the 80% target.")
  expect_identical(h$dashboard_sample_size_takeaway(40, .796, .8, FALSE),
                   "At 40 trials, the chance of success is 79.6%, short of the 80.0% target.")
  expect_identical(h$dashboard_sample_size_takeaway(50, .8, .8, TRUE),
                   "Use 50 trials. The chance of success is 80%, meeting the 80% target.")
  fit <- dashboard_test_fit()
  limits <- hdi(fit, param = "dprime_pop")
  expect_identical(h$dashboard_panel_takeaway(fit),
    paste0("Estimated population median d′ is 1.00 (95% interval ",
           h$dashboard_fmt_interval(limits[1L], limits[2L]), ")."))
})

test_that("Compare snippet and chart reproduce both methods on a shared axis", {
  h <- dashboard_test_env()
  options <- list(correct = 10, total = 10, method = "triangle",
                  dprime_prior = prior_uniform(0, 1), hdi_prob = 0.95)
  fit <- do.call(discrim_bayes, options)
  freq <- h$dashboard_frequentist_1d(10, 10)
  ctx <- new.env(parent = globalenv())
  invisible(capture.output(eval(parse(text = h$dashboard_compare_tab_code(options, 1, .95)), ctx)))
  expect_identical(ctx$frequentist, freq)
  expect_equal(ctx$comparison, h$dashboard_compare_tab_table(freq, fit, 1, .95))
  expect_match(ctx$other_priors, "d′", fixed = TRUE)
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    chart <- h$dashboard_plot_compare(freq, fit, 1, .95)
    expect_equal(chart$coordinates$limits$x, c(0, 1.1 * freq$lower))
    expect_true(any(vapply(chart$layers, function(layer) {
      !is.null(layer$geom_params$arrow)
    }, logical(1))))
    finite <- h$dashboard_frequentist_1d(12, 30)
    finite_chart <- h$dashboard_plot_compare(finite, discrim_bayes(12, 30), 1, .95)
    layers <- ggplot2::ggplot_build(finite_chart)$data
    segment <- layers[[which(vapply(finite_chart$layers, function(layer) {
      inherits(layer$geom, "GeomSegment")
    }, logical(1)))]]
    expect_equal(segment$x, finite$lower)
    expect_equal(segment$xend, finite$upper)
    expect_identical(chart$coordinates$clip, "off")
    freq_layers <- Filter(function(layer) {
      "label" %in% names(layer) && "Frequentist interval" %in% layer$label
    }, ggplot2::ggplot_build(chart)$data)
    expect_length(freq_layers, 1L)
    expect_identical(toupper(freq_layers[[1L]]$colour[1L]), toupper(h$dashboard_muted))
    hex_lum <- function(hex) {
      srgb <- as.numeric(grDevices::col2rgb(hex)) / 255
      lin <- ifelse(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055)^2.4)
      sum(lin * c(0.2126, 0.7152, 0.0722))
    }
    contrast <- (hex_lum(h$dashboard_page) + 0.05) / (hex_lum(h$dashboard_muted) + 0.05)
    expect_gte(contrast, 4.5)
    expect_gte(chart$theme$text$size, 12)
    expect_s3_class(h$dashboard_plot_contour(list(d = 1:3, tau = 1:3,
      density = matrix((1:9) / 9, 3)))$layers[[1L]]$geom, "GeomContour")
  }
  h$requireNamespace <- function(...) FALSE
  chart <- h$dashboard_plot_compare(freq, fit, 1, .95)
  expect_equal(chart$xlim, c(0, 1.1 * freq$lower))
  expect_true(chart$arrow)
  expect_equal(h$dashboard_plot_posterior(fit, .5, .95)$xlim[1], fit$integration_bounds$d_prime[1])
  ordinary <- discrim_bayes(12, 30)
  expect_lt(h$dashboard_plot_posterior(ordinary, 1, .95)$xlim[2], 4)
})

test_that("Panel gives an installation path and data without a sampler", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  app$dashboard_cmdstan_status <- function() list(available = FALSE, message = "Install CmdStan")
  shiny::testServer(app$server, {
    session$setInputs(tier2_dataset = "moderate_difference")
    expect_false(output$tier2_available)
    expect_null(output$tier2_run_ui$html)
    expect_match(output$tier2_backend$html, "Install CmdStan to fit this model.", fixed = TRUE)
    expect_match(output$tier2_backend$html, "cmdstanr::install_cmdstan", fixed = TRUE)
    expect_false(output$tier2_has_groups)
    session$setInputs(tier2_dataset = "high_heterogeneity")
    expect_true(output$tier2_has_groups)
    expect_false(output$tier2_available)
    expect_match(output$tier2_preview, "P01", fixed = TRUE)
  })
})


test_that("sample-size range error identifies the Details control", {
  h <- dashboard_test_env()
  opts <- utils::modifyList(dashboard_test_assurance(), list(n_min = 12L, n_max = 8L))
  expect_error(do.call(h$dashboard_assurance_scan, opts),
               "Maximum n must be at least the minimum n (12), which is set in Details.",
               fixed = TRUE)
})

test_that("Shiny uses the visible defaults and translates duplicate support warnings", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  html <- as.character(app$ui)
  default_number <- function(id) {
    tag <- regmatches(html, regexpr(paste0('<input[^>]* id="', id, '"[^>]*>'), html))
    as.numeric(sub('^.* value="([^"]+)".*$', '\\1', tag))
  }
  values <- c(two_na = 20, two_hits = 16, two_nb = 20, two_fa = 3, two_rope = 1,
              compare_n = 30, compare_k = 12, compare_rope = 1)
  actual <- vapply(names(values), default_number, numeric(1))
  expect_identical(actual, values)
  shiny::testServer(app$server, {
    do.call(session$setInputs, c(as.list(actual), list(
      two_method = "anota", two_hdi = .95, two_d_family = "HalfNormal", two_d_scale = 1.5,
      two_t_family = "Normal", two_t_loc = 0, two_t_scale = 2,
      compare_mode = "Prior sensitivity", compare_method = "triangle", compare_hdi = .95,
      compare_presets = names(app$dashboard_presets())[1:3])))
    fit <- discrim_bayes(method = "anota", hits = 16, n_a = 20, false_alarms = 3, n_not_a = 20)
    expect_identical(output$two_takeaway, app$dashboard_two_takeaway("anota", 1, prob_different(fit, 1)))
    expect_identical(output$compare_caption,
      "Across these priors, the chance of a difference that matters runs from 15% to 35%.")
    session$setInputs(one_method = "triangle", one_n = 30, one_k = 12, one_rope = 1,
      one_hdi = .95, one_prior_family = "Uniform", one_prior_lo = 2, one_prior_hi = 4)
    expect_length(one()$messages, 1L)
    expect_match(output$one_messages$html, "d′", fixed = TRUE)
    expect_false(grepl("d_prime", output$one_messages$html, fixed = TRUE))
  })
})

test_that("panel and contour charts respect their supports in both graphics engines", {
  h <- dashboard_test_env()
  fit <- dashboard_test_fit()
  fit$draws$dprime_pop <- seq(1e-9, 1e-8, length.out = 40)
  table <- summary(fit, include_panelists = TRUE)
  table$mean <- table$mean * 1e-9
  table$hdi_low <- table$hdi_low * 1e-9
  table$hdi_high <- table$hdi_high * 1e-9
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  for (base in c(FALSE, TRUE)) {
    if (!base && !requireNamespace("ggplot2", quietly = TRUE)) next
    if (base) h$requireNamespace <- function(...) FALSE
    population <- h$dashboard_plot_panel_posterior(fit)
    variance <- if (base) population$xlim else population$coordinates$limits$x
    expect_equal(variance[1L], 0)
    forest <- h$dashboard_plot_forest(table)
    xlim <- if (base) graphics::par("usr")[1:2] else forest$coordinates$limits$x
    expect_equal(xlim[1L], 0)
    expect_gt(xlim[2L], max(table$hdi_high))
    for (lower in c(-0.5, 0)) {
      surface <- list(d = seq(lower, 1, length.out = 3), tau = 1:3,
                      density = matrix((1:9) / 9, 3))
      contour <- h$dashboard_plot_contour(surface)
      domain <- if (base) graphics::par("usr")[1:2] else {
        ggplot2::ggplot_build(contour)$layout$panel_params[[1L]]$x.range
      }
      expect_equal(domain, c(lower, 1))
    }
  }
})

test_that("power matches exact sensR on the shipped psychometric scale", {
  skip_if_not_installed("sensR")
  env <- dashboard_test_env()
  for (protocol in unname(env$dashboard_protocols)) {
    for (goal in c("difference", "similarity")) {
      input <- if (goal == "difference") c(0.5, 1.5) else c(1.5, 0.25)
      p <- sensBayes::psi(c(0, input), protocol)
      pd <- (p - p[1L]) / (1 - p[1L])
      curve <- env$dashboard_frequentist_power_curve(protocol, goal, input[2L], 10, 120, input[1L], 0.95)
      oracle <- vapply(curve$n, function(n) sensR::discrimPwr(
        pdA = pd[3L], pd0 = pd[2L], pGuess = p[1L], sample.size = n,
        statistic = "exact", test = goal, alpha = 1 - 0.95), numeric(1L))
      expect_lt(max(abs(curve$Frequentist - oracle)), 1e-10)
      expect_true(all(curve[["Frequentist boundary"]] <= 1 - 0.95))
      stable <- env$dashboard_stable_scan(curve$n, curve$Frequentist, .8)
      if (stable$stable && stable$n > 10) {
        expected <- sensR::discrimSS(pdA = pd[3L], pd0 = pd[2L], pGuess = p[1L],
                                    statistic = "stable.exact", test = goal,
                                    alpha = 1 - 0.95, target.power = .8)
        expect_equal(stable$n, expected)
      }
    }
  }
})

test_that("both comparisons use their reported sample sizes at the boundary", {
  skip_on_cran()
  env <- dashboard_test_env()
  settings <- list(method = "triangle", criterion = "difference", design_prior = 1.5,
    analysis_prior = prior_half_normal(), n_min = 10, n_max = 120, target_assurance = .8,
    delta = .5, prob_threshold = .95, max_hdi_width = 1.2, hdi_prob = .95)
  comparison <- do.call(env$dashboard_sample_size_comparison, settings)
  expect_equal(c(comparison$bayesian$n, comparison$frequentist$n), c(99, 76))
  table <- env$dashboard_sample_size_table(comparison, 10, 120, .8)
  expect_identical(table[["Wrong call if d′ = δ"]], c("2%", "4%"))
  eval_env <- new.env(parent = environment())
  invisible(capture.output(eval(parse(text = env$dashboard_sample_size_code(settings)), eval_env)))
  expect_identical(eval_env$comparison$table, comparison$table)
  for (goal in c("difference", "similarity")) {
    empty <- env$dashboard_frequentist_power_curve("twoafc", goal, .5, 1, 1, .5, .999)
    expect_equal(empty$Frequentist, 0)
    expect_equal(empty[["Frequentist cutoff"]], if (goal == "difference") 2 else -1)
  }
  settings$n_max <- 20
  settings$design_prior <- .5
  comp <- do.call(env$dashboard_sample_size_comparison, settings)
  expect_match(do.call(env$dashboard_comparison_takeaway, c(list(result = comp), settings)),
               "equal to the 0.50 limit", fixed = TRUE)
  settings$analysis_prior <- prior_uniform(1, 2)
  comp <- do.call(env$dashboard_sample_size_comparison, settings)
  expect_match(do.call(env$dashboard_comparison_takeaway, c(list(result = comp), settings)),
               "The analysis prior is already", fixed = TRUE)
  expect_equal(env$dashboard_window_design(prior_uniform(0, 1e20), .5, "difference"),
               list(mean = 4, side = .9375), tolerance = 1e-10)
  scan <- env$dashboard_stable_scan(2:5, c(.8, .79, .8, .79999), .8)
  expect_equal(scan, list(n = 5L, chance = .79999, stable = FALSE, dipped = TRUE))
  expect_equal(env$dashboard_miss_percent(scan$chance, .8), "just below 80%")
  expect_equal(env$dashboard_stable_scan(2:5, c(.8, .79, .8, .81), .8)$n, 4L)
  expect_equal(env$dashboard_stable_scan(2:5, c(.1, .3, .3, .2), .8)$n, 3L)
})

test_that("historical CSV validates complete rows, formats and safe protocols", {
  env <- dashboard_test_env()
  rows <- env$dashboard_parse_historical_csv(env$dashboard_history_sample)
  expect_equal(nrow(rows), 6)
  expect_setequal(rows$protocol, c("triangle", "tetrad", "twoafc"))
  expect_equal(env$dashboard_parse_historical_csv(charToRaw(
    '\ufeff"correct",total,"protocol"\r\n0,2147483647,"2-AFC"\r\n'))$total, 2147483647)
  for (bad in list(as.raw(255L), "correct,total,protocol,protocol\n0,1,Tetrad,Tetrad",
    "correct,total,protocol\n0,1,Tetrad,", "correct,total,protocol\n0,1,Tetrad\r",
    'correct,total,protocol\n0,1,"Tet\nrad"', "correct,total,protocol\n=1,2,triangle",
    "correct,total,protocol\n0,2,+triangle", "correct,total,protocol\n0,2147483648,triangle",
    "correct,total,protocol\n0,1,samediff", strrep("a", 1000001))) {
    expect_error(env$dashboard_parse_historical_csv(bad))
  }
  expect_error(env$dashboard_parse_historical_csv(
    paste0("correct,total,protocol\n", strrep("0,2,hexad\n", 501))), "500")
})

test_that("Shiny historical analysis preserves the library and clears invalid results", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  shiny::testServer(app$server, {
    session$setInputs(compare_mode = "Use past tests", hist_preset = "Consistent category",
      hist_method = "tetrad", hist_n = 31, hist_k = 16, hist_rope = 1.5, hist_hdi = .95,
      hist_safeguard = .2, hist_csv_source = "paste", hist_paste = app$dashboard_history_sample)
    expect_match(output$hist_takeaway, "No conflict with past tests.", fixed = TRUE)
    expect_identical(output$hist_plot$alt, output$hist_takeaway)
    expect_equal(history_table()[["Weight on history"]], c("—", "87%", "100%"))
    expect_match(output$hist_footnote, "25 past tests", fixed = TRUE)
    session$setInputs(hist_k = 27)
    expect_match(output$hist_footnote, "Mild tension", fixed = TRUE)
    session$setInputs(hist_k = 28)
    expect_match(output$hist_footnote, "Strong conflict", fixed = TRUE)
    expect_false(grepl("Before this result", output$hist_footnote, fixed = TRUE))
    session$setInputs(hist_safeguard = 0)
    expect_equal(nrow(history_table()), 2L)
    expect_match(output$hist_takeaway, "safeguard is off", fixed = TRUE)
    expect_no_warning({
      session$setInputs(hist_preset = "Prior conflict", hist_k = 16, hist_safeguard = .2)
      sizes <- history_ess()
    })
    expect_true(attr(sizes$bare, "non_monotone"))
    session$setInputs(hist_preset = "Your data", hist_k = 16)
    expect_match(output$hist_footnote, "6 past tests (sample data)", fixed = TRUE)
    expect_identical(output$hist_editor_label, "Edit past tests (6)")
    session$setInputs(hist_paste = "invalid,csv")
    expect_match(output$hist_csv_error$html, "exactly these CSV headers", fixed = TRUE)
    expect_error(history_table(), class = "shiny.silent.error")
    session$setInputs(hist_paste = sub("12,30", "13,30", app$dashboard_history_sample))
    expect_false(grepl("sample data", output$hist_footnote, fixed = TRUE))
    expect_equal(nrow(history_library()$value), 6L)
  })
})

test_that("exact power permits the sensR rounded alpha tie", {
  env <- dashboard_test_env()
  curve <- env$dashboard_frequentist_power_curve(
    "twoafc", "similarity", 0, 2, 2, 0.74161431718711579, .91)
  expect_equal(curve$Frequentist, .25)
  expect_equal(curve[["Frequentist cutoff"]], 0)
  expect_equal(curve[["Frequentist boundary"]], .09)
})

test_that("large library cache retains exact data and weights", {
  env <- dashboard_test_env()
  rows <- data.frame(correct = rep(3000, 500), total = 5000, protocol = "Triangle")
  library <- env$dashboard_csv_text(rows)
  expect_gt(nchar(library, type = "bytes"), 10500)
  studies <- env$dashboard_parse_historical_csv(library)
  expect_equal(nrow(studies), 500L)
  calls <- 0
  cache <- env$dashboard_history_cache(function(studies) {
    calls <<- calls + 1
    map <- prior_uniform(0, 8)
    list(studies = studies, map_prior = map, robust_component = prior_half_normal(),
         prior = map, robust_weight = 0)
  }, keep = 2L)
  first <- cache(studies)
  expect_identical(first, cache(studies))
  expect_equal(calls, 1)
  revised <- env$dashboard_history_safeguard(cache(studies), .3)
  expect_equal(revised$robust_weight, .3)
  expect_equal(revised$prior$weights, c(.7, .3))
  expect_identical(cache(studies), first)
  alternate <- transform(studies, correct = correct - 1)
  expect_identical(cache(alternate)$studies, alternate)
  expect_identical(cache(studies), first)
  expect_equal(calls, 2)
})

test_that("design quadrature resolves normal exponential tails", {
  env <- dashboard_test_env()
  result <- env$dashboard_window_design(prior_normal(-10000, 1), .0001, "difference")
  expect_lt(abs(result$mean - 9.9999998e-5), 1e-12)
  expect_lt(abs(result$side - exp(-1)), 2e-8)
})

test_that("sample-size copy shares precision across the two rows and takeaway", {
  env <- dashboard_test_env()
  b <- list(n = 120, chance = .803, stable = FALSE, dipped = TRUE)
  f <- list(n = 100, chance = .802, stable = FALSE, dipped = FALSE)
  table <- data.frame(n = c(100, 120), "Bayesian boundary" = .05,
                      "Frequentist boundary" = .04, check.names = FALSE)
  result <- list(table = table, bayesian = b, frequentist = f, design_side = 1,
                 prior_side = .2)
  expect_identical(env$dashboard_comparison_takeaway(
    result, "difference", 1.5, 10, 120, .804, .5, .95),
    "Bayesian dips to 80.3% at 120 and Frequentist reaches only 80.2% by 120, short of 80.4%.")
  rows <- env$dashboard_sample_size_table(result, 10, 120, .804)
  expect_identical(rows[["Trials needed"]][1L], "Dips below 80.4% at 120")
  expect_identical(rows[["Chance at n"]], c("80.3% (n = 120)", "80.2% (n = 100)"))
})

test_that("uploaded history keeps pasted sample provenance separate", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  local({
    path <- tempfile(fileext = ".csv")
    on.exit(unlink(path))
    writeLines("correct,total,protocol\n13,20,Tetrad", path)
    shiny::testServer(app$server, {
      session$setInputs(hist_csv_source = "paste", hist_paste = app$dashboard_history_sample)
      expect_true(history_sample_data())
      expect_match(names(history_choices())[3L], "(sample data)", fixed = TRUE)
      session$setInputs(hist_csv_source = "file",
                        hist_upload = list(datapath = path, size = file.info(path)$size))
      expect_false(history_sample_data())
      expect_equal(nrow(history_library()$value), 1L)
      expect_identical(names(history_choices())[3L], "Your past tests")
      session$setInputs(hist_csv_source = "paste")
      expect_true(history_sample_data())
      expect_match(names(history_choices())[3L], "(sample data)", fixed = TRUE)
      expect_equal(nrow(history_library()$value), 6L)
    })
  })
})

test_that("Ranking presets, CSV labels and pre-flight caps are deterministic", {
  h <- dashboard_test_env()
  presets <- h$dashboard_ranking_presets()
  expect_identical(names(presets), c("Three-product test", "Unanimous ranking",
    "Ennis & Ennis (2013) Table 3", "McKeon single gifts", "Subject panel (hierarchical)"))
  expect_equal(unname(vapply(presets, function(data) sum(data$counts * data$weights), numeric(1L))),
               c(32, 30, 1000, 178, 72))
  for (study in presets) {
    canonical <- h$dashboard_ranking_csv(study)
    restored <- h$dashboard_parse_ranking_csv(canonical)
    expect_identical(restored$rankings, study$rankings)
    expect_identical(restored$counts, study$counts)
    expect_identical(restored$subjects, study$subjects)
  }
  expect_length(presets[[5L]]$rankings, 23)
  expect_identical(unique(presets[[5L]]$subjects), sprintf("P%02d", 1:12))
  study <- h$dashboard_parse_ranking_csv(paste0(
    "\ufeffranking,count,weight,subject_id\nA|B|C,2,.5,01\nC;B;A,3,1,1\n",
    "A;B;C,1,1,NA\nZ;Y,0,1,Z\n"))
  expect_identical(study$products, c("A", "B", "C"))
  expect_identical(study$subjects, c("01", "1", "NA"))
  expect_equal(sum(study$weights * study$counts), 5)
  expect_identical(h$dashboard_ranking_tier(study, "free", FALSE), 2L)
  expect_identical(h$dashboard_ranking_tier(study, "equal", TRUE), 2L)
  expect_error(h$dashboard_ranking_tier(study, "equal", TRUE, draws = 1), "2")
  expect_error(h$dashboard_ranking_tier(h$dashboard_parse_ranking_csv("ranking\nA;B\nA;B;C"),
                                       "free", FALSE), "block size")
  expect_error(h$dashboard_ranking_tier(h$dashboard_parse_ranking_csv("ranking,subject_id\nA;B,01"),
                                       "equal", TRUE), "two active subjects")
  a <- paste(sprintf("P%02d", 0:11), collapse = ";")
  b <- paste(sprintf("P%02d", 1:12), collapse = ";")
  wide <- h$dashboard_parse_ranking_csv(paste("ranking", a, b, sep = "\n"))
  repeated <- h$dashboard_parse_ranking_csv(paste0("ranking,subject_id\n", a, ",01\n", a, ",1\n"))
  expect_error(h$dashboard_ranking_tier(wide, "equal", FALSE), "DP transitions")
  expect_identical(h$dashboard_ranking_tier(repeated, "equal", FALSE), 2L)
  expect_error(h$dashboard_ranking_tier(repeated, "equal", TRUE), "DP transitions")
  a <- paste(letters[1:8], collapse = ";")
  b <- paste(letters[c(1:7, 9)], collapse = ";")
  expect_error(h$dashboard_parse_ranking_csv(paste("ranking", a, b, sep = "\n")), "50,000")
  expect_error(h$dashboard_parse_ranking_csv(paste(c("ranking", paste0("A", 1:11, ";B", 1:11)),
                                                   collapse = "\n")), "20")
})

test_that("Ranking CSV rejects malformed input and the selector labels remain unique", {
  h <- dashboard_test_env()
  malformed <- list(
    c(charToRaw("ranking\nA;B"), as.raw(255)), c(charToRaw("ranking\nA;B"), as.raw(0)),
    charToRaw(strrep("x", 1000001)), "ranking,count,count\nA;B,1,1",
    "ranking,extra\nA;B,x", "ranking,count\nA;B,1,2", "ranking,count\nA;B",
    "ranking\n", paste0("ranking\n", strrep("A;B\n", 2001)),
    "ranking\nA;B|C", "ranking\nA;;B", "ranking\nA;B;", "ranking\nA|B|",
    "ranking\n;A;B", "ranking\nA;A", 'ranking\n"A;B\nC"',
    "ranking,count\nA;B,1e0", "ranking,count\nA;B,1.0", "ranking,count\nA;B,2147483648",
    "ranking,count\nA;B,", "ranking,weight\nA;B,NaN", "ranking,weight\nA;B,",
    "ranking,weight\nA;B,-1", "ranking,weight\nA;B,1e16",
    "ranking,count\nA;B,0", "ranking,count,subject_id\nA;B,1,01\nX;Y,0,"
  )
  for (text in malformed) expect_error(h$dashboard_parse_ranking_csv(text))
  fallback <- "Zero-sum centering (average = 0)"
  products <- c("Mean (zero-sum)", fallback, paste0(fallback, " [centering]"), "__mean__")
  expect_length(unique(h$dashboard_ranking_reference_choices(products)), 5)
  expect_false("center:mean" %in% names(h$dashboard_ranking_reference_choices(c("a", "mean"))))
  study <- h$dashboard_parse_ranking_csv("ranking,count\na;mean,4")
  options <- h$dashboard_ranking_options(reference_key = "item:1")
  args <- h$dashboard_ranking_arguments(study, options)
  expect_identical(args$products, c("mean", "a"))
  expect_null(args$reference)
  expect_false(h$dashboard_ranking_cmdstan_status(
    path = tempdir, version = function() stop("Do not query version for an empty directory"), installed = TRUE))
})

test_that("Ranking plots paint contrast-safe cells and snippets quote hostile labels", {
  h <- dashboard_test_env()
  study <- h$dashboard_parse_ranking_csv('ranking,count\n"=1+1;O\'Neil <script>",12')
  opts <- h$dashboard_ranking_options()
  sampling <- list(backend = "quadrature")
  fit <- h$dashboard_fit_ranking(study, opts, sampling)
  snippet <- h$dashboard_ranking_code(study, opts, sampling, "Your data")
  scope <- new.env()
  invisible(capture.output(eval(parse(text = snippet), envir = scope)))
  expect_equal(scope$fit$product_summary, fit$product_summary)
  expect_identical(h$dashboard_sanitize_csv(fit$product_summary)$product[1L], "'=1+1")
  expect_match(h$dashboard_ranking_takeaway(fit, study), "All observed rankings agree.", fixed = TRUE)
  contrast <- h$dashboard_ranking_heatmap_colors(seq(0, 1, .01))
  expect_gte(min(contrast$contrast), 4.58)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    expect_s3_class(h$dashboard_plot_ranking_forest(fit), "ggplot")
    fig <- h$dashboard_plot_ranking_heatmap(fit)
    expect_s3_class(fig, "ggplot")
    expect_equal(fig$data$foreground,
                 h$dashboard_ranking_heatmap_colors(as.vector(fit$rank_probabilities))$foreground)
  }
  old <- options(sensBayes.dashboard_disable_ggplot2 = TRUE)
  on.exit(options(old), add = TRUE)
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  expect_no_error(h$dashboard_plot_ranking_forest(fit))
  base <- h$dashboard_plot_ranking_heatmap(fit)
  expect_gte(min(base$contrast), 4.58)
  expect_equal(base$foreground,
               h$dashboard_ranking_heatmap_colors(as.vector(fit$rank_probabilities))$foreground)
})

test_that("Ranking testServer routes preflight, uploads, and snapshot downloads", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  be_checks <- 0L
  state <- new.env()
  state$available <- FALSE
  state$fail <- FALSE
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) {
    be_checks <<- be_checks + 1L
    state$available
  }
  real_fit <- app$dashboard_fit_ranking
  fit <- real_fit(app$rank_presets[[1L]], app$dashboard_ranking_options(), list(backend = "quadrature"))
  runs <- 0L
  app$dashboard_fit_ranking <- function(data, options, sampling) {
    if (sampling$backend == "quadrature") return(real_fit(data, options, sampling))
    runs <<- runs + 1L
    if (state$fail) stop("mock sampler failed")
    warning("fit warning")
    fit$diagnostics <- list(divergences = 0L, max_rhat = 1)
    fit
  }
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path), add = TRUE)
  writeLines(c("ranking,count", "A;B,12"), path)
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Three-product test")
    expect_identical(rank_result()$fit$engine, "quadrature")
    code <- output$rank_code
    session$setInputs(rank_prior_sd = 3)
    expect_false(identical(output$rank_code, code))
    expect_identical(be_checks, 0L)
    session$setInputs(rank_dataset = "Your data", rank_source = "paste",
                      rank_paste = app$dashboard_ranking_sample)
    expect_true(rank_sample_data())
    session$setInputs(rank_source = "file",
                      rank_upload = list(datapath = path, size = file.info(path)$size))
    expect_false(rank_sample_data())
    session$setInputs(rank_dependency = "free")
    expect_match(rank_request()$messages, "block size")
    expect_false(rank_can_sample())
    expect_identical(be_checks, 0L)
    session$setInputs(rank_dependency = "equal", rank_source = "paste")
    expect_true(rank_sample_data())
    session$setInputs(rank_dataset = "McKeon single gifts", rank_dependency = "free", rank_draws = 1L)
    expect_true(rank_needs_sampling())
    expect_false(rank_can_sample())
    expect_identical(be_checks, 0L)
    expect_match(as.character(output$rank_messages$html), "Draws per chain")
    session$setInputs(rank_draws = 1000L)
    expect_false(rank_can_sample())
    expect_match(as.character(output$rank_backend_prompt$html), "Install CmdStan")
    state$available <- TRUE
    session$setInputs(rank_delta = .6, rank_run = 1)
    expect_identical(runs, 1L)
    expect_true("fit warning" %in% rank_result()$messages)
    code <- output$rank_code
    session$setInputs(rank_draws = 10L)
    expect_true(rank_result()$stale)
    expect_identical(output$rank_code, code)
    state$fail <- TRUE
    session$setInputs(rank_run = 2)
    expect_match(rank_run_messages()$messages, "mock sampler failed")
    expect_identical(output$rank_code, code)
    expect_match(as.character(output$rank_messages$html), "mock sampler failed")
    session$setInputs(rank_delta = .8)
    expect_false(grepl("mock sampler failed", as.character(output$rank_messages$html), fixed = TRUE))
    session$setInputs(rank_dataset = "Ennis & Ennis (2013) Table 3")
    expect_false(grepl("mock sampler failed", as.character(output$rank_messages$html), fixed = TRUE))
    session$setInputs(rank_dataset = "Unanimous ranking", rank_dependency = "equal")
    expect_false(rank_result()$stale)
    expect_identical(rank_result()$fit$engine, "quadrature")
  })
})


test_that("ranking CSV honors quote boundaries, Unicode trimming and underflow", {
  h <- new.env()
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes"), envir = h)
  malformed <- c(
    'ranking,count\nA;B,"1"0\n', 'ranking\n"A;B"C\n', 'ranking\nA"B;C\n',
    "\nranking\nA;B\n", "\ufeff\ufeffranking\nA;B\n",
    "ranking,weight\nA;B,1\nA;B,1e-999\n", "ranking,weight\nA;B,1\nA;B,-1e-999\n",
    paste0("ranking\n", strrep("x", 131071L), ";B\n")
  )
  for (csv in malformed) expect_error(h$dashboard_parse_ranking_csv(csv))
  data <- h$dashboard_parse_ranking_csv(paste0(
    '\ufeffranking,count,weight,subject_id\r\n"A""s;B",1,.004,"\u001c01\u001f"\r\n',
    '\r\nC;D,1,-0e-999,02\r\n'
  ))
  expect_identical(data$rankings, list(c('A"s', "B")))
  expect_identical(data$subjects, "01")
  expect_identical(data$weights, .004)
  expect_identical(h$dashboard_ranking_preview(data)$Weight, "0.004")
  wide <- h$dashboard_parse_ranking_csv(paste0("ranking\n", strrep("x", 131070L), ";B"))
  expect_identical(wide$weights, 1)
})

test_that("ranking ties follow maximum probabilities and product order", {
  skip_on_cran()
  h <- new.env()
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes"), envir = h)
  data <- h$dashboard_parse_ranking_csv("ranking,count\nA;B;C;D,5\nD;C;B;A,5\n")
  tab <- data.frame(product = LETTERS[1:4], mean = c(1, 0, 0, -1),
                    prob_best = c(0, .5, .5, 0))
  fit <- list(products = data$products, product_summary = tab[4:1, ], reference = "A")
  expect_identical(h$dashboard_ranking_takeaway(fit, data), "Top products are closely tied (B, C).")
  data <- h$dashboard_parse_ranking_csv("ranking,count\nA;B;C,5\nC;B;A,5\n")
  fit <- h$dashboard_fit_ranking(data, h$dashboard_ranking_options(), list(backend = "quadrature"))
  expect_identical(h$dashboard_ranking_takeaway(fit, data), "Top products are closely tied (A, C).")
  tau <- h$dashboard_ranking_tau_table(
    data.frame(mean = .74, sd = .20, median = .70, hdi_low = .42, hdi_high = 1.15), .95)
  expect_identical(names(tau), c("Mean", "SD", "Median", "95% interval"))
  expect_identical(unname(as.character(tau[1L, ])), c("0.74", "0.20", "0.70", "0.42 to 1.15"))
})

test_that("ranking base-R plots accommodate twenty long product labels", {
  h <- new.env()
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes"), envir = h)
  products <- paste0(sprintf("Product %02d ", 1:20), strrep("long label ", 6))
  tab <- data.frame(product = products, mean = 1:20, sd = .5, hdi_low = (1:20) - .5,
                    hdi_high = (1:20) + .5, prob_best = rep(.05, 20))
  fit <- list(products = products, product_summary = tab, reference = products[1L],
              rank_probabilities = matrix(.05, 20, 20, dimnames = list(products, as.character(1:20))))
  expect_equal(h$dashboard_ranking_forest_height(20L), 620)
  expect_equal(h$dashboard_ranking_heatmap_height(20L), 584)
  expect_true(all(nchar(h$dashboard_ranking_axis_labels(products)) == 29L))
  expect_identical(h$dashboard_ranking_summary_table(fit, .95)$Product, products)
  old_options <- options(sensBayes.dashboard_disable_ggplot2 = TRUE)
  on.exit(options(old_options), add = TRUE)
  dev <- dashboard_open_device(width = 358/96, height = 620/96)
  on.exit(dashboard_close_device(dev), add = TRUE)
  forest <- h$dashboard_plot_ranking_forest(fit)
  expect_identical(forest$product, products)
  expect_identical(forest$position, seq_len(20L))
  expect_equal(nrow(h$dashboard_plot_ranking_heatmap(fit)), 400)
})

test_that("Ranking client reference resets on presets and restores custom labels", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes"), envir = app)
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Three-product test", rank_reference = "item:0")
    session$setInputs(rank_reference = "item:2")
    expect_identical(rank_request()$value$options$reference_key, "item:2")
    session$setInputs(rank_dataset = "Unanimous ranking")
    expect_identical(rank_request()$value$options$reference_key, "item:0")
    session$setInputs(rank_reference = "item:0")
    session$setInputs(rank_dataset = "Your data", rank_source = "paste",
                      rank_paste = "ranking,count\nA;B;C,12\nB;A;C,7")
    session$setInputs(rank_reference = "item:2")
    session$setInputs(rank_paste = "ranking,count\nC;A;B,13\nB;A;C,7")
    expect_identical(rank_request()$value$options$reference_key, "item:0")
    session$setInputs(rank_reference = "item:0")
    session$setInputs(rank_dataset = "Three-product test")
    session$setInputs(rank_reference = "item:1")
    session$setInputs(rank_dataset = "Your data")
    expect_identical(rank_request()$value$options$reference_key, "item:0")
    expect_identical(rank_reference_state()$products[1L], "C")
  })
})

test_that("Ranking automatic subject effects yield to an explicit client choice", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes"), envir = app)
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) FALSE
  with_subjects <- "ranking,count,subject_id\nA;B;C,12,01\nB;A;C,7,02"
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Your data", rank_source = "paste",
                      rank_paste = "ranking,count\nA;B,10", rank_hierarchical = FALSE)
    expect_false(rank_hierarchical())
    session$setInputs(rank_dataset = "Unanimous ranking")
    session$setInputs(rank_dataset = "Your data", rank_paste = with_subjects)
    expect_true(rank_hierarchical())
    session$setInputs(rank_hierarchical = TRUE)
    expect_true(rank_hierarchical())
    session$setInputs(rank_hierarchical = FALSE, rank_hierarchy_choice = FALSE)
    expect_false(rank_hierarchical())
    session$setInputs(rank_paste = sub("12", "13", with_subjects, fixed = TRUE))
    expect_false(rank_request()$value$options$hierarchical)
    session$setInputs(rank_dataset = "Unanimous ranking")
    session$setInputs(rank_dataset = "Your data")
    expect_false(rank_request()$value$options$hierarchical)
  })
})


test_that("Ranking ignores inactive threshold and subject settings in fits and code", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes"), envir = app)
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) FALSE
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Three-product test")
    code <- output$rank_code
    session$setInputs(rank_dependency = "free", rank_concentration = 0, rank_sigma = -1)
    expect_match(rank_request()$messages, "Threshold concentration must be positive")
    session$setInputs(rank_dependency = "equal")
    expect_identical(input$rank_concentration, 0)
    expect_identical(input$rank_sigma, -1)
    expect_identical(rank_request()$value$options$concentration, 2)
    expect_identical(rank_request()$value$options$sigma, .5)
    expect_identical(rank_result()$fit$engine, "quadrature")
    expect_identical(output$rank_code, code)
    session$setInputs(rank_dependency = "free")
    expect_match(rank_request()$messages, "Threshold concentration must be positive")
    session$setInputs(rank_dataset = "Subject panel (hierarchical)", rank_dependency = "equal",
                      rank_sigma = -1)
    expect_match(rank_request()$messages, "Between-subject SD prior scale must be positive")
    session$setInputs(rank_hierarchical = FALSE, rank_hierarchy_choice = FALSE)
    expect_identical(rank_request()$value$options$sigma, .5)
    expect_identical(rank_result()$fit$engine, "quadrature")
    expect_false(grepl("sigma_prior", output$rank_code, fixed = TRUE))
  })
})

test_that("ranking plot labels preserve both ends and reserve other products' labels", {
  h <- new.env()
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes"), envir = h)
  recipes <- paste("Strawberry yogurt low sugar recipe", c("A", "B"))
  expect_identical(h$dashboard_ranking_axis_labels(recipes),
                   c("Strawberry yog…sugar recipe A", "Strawberry yog…sugar recipe B"))
  names <- paste0("Vanilla yogurt long shared prefix ", c("CONTROL", "VARIANT"),
                  " and the same long ingredient suffix")
  shared <- paste0(substr(names[1], 1L, 12L), "…",
                   substr(names[1], nchar(names[1]) - 11L, nchar(names[1])))
  products <- c(recipes, names, paste0(shared, " (1)"))
  labels <- h$dashboard_ranking_axis_labels(products)
  expect_identical(labels[3:5], paste0(shared, c(" (2)", " (3)", " (1)")))
  expect_length(unique(labels), length(products))
  expect_true(all(nchar(labels) <= 29L))
  if (h$dashboard_use_ggplot2()) {
    m <- length(products)
    tab <- data.frame(product = products, mean = rev(seq_len(m)),
                      hdi_low = rev(seq_len(m)), hdi_high = rev(seq_len(m)))
    fit <- list(products = products, product_summary = tab, reference = products[1L],
                rank_probabilities = matrix(1 / m, m, m, dimnames = list(products, NULL)))
    forest <- h$dashboard_plot_ranking_forest(fit)
    heatmap <- h$dashboard_plot_ranking_heatmap(fit)
    expect_identical(forest$scales$get_scales("y")$labels, rev(labels))
    expect_identical(heatmap$scales$get_scales("y")$labels, rev(labels))
  }
})


test_that("Ranking MLE tables, portable code and forest plots share the interval level", {
  skip_on_cran()
  h <- dashboard_test_env()
  data <- h$dashboard_ranking_presets()[["Three-product test"]]
  opts <- h$dashboard_ranking_options(level = .8)
  mle <- h$dashboard_fit_ranking_mle(data, opts)
  fit <- h$dashboard_fit_ranking(data, opts, list(backend = "quadrature"))
  expect_true(mle$converged)
  expect_identical(names(h$dashboard_ranking_mle_product_table(fit, mle, .8)),
    c("Product", "Bayes d′", "Bayes 80% HDI", "MLE d′", "MLE 80% CI", "Chance best"))
  pairs <- h$dashboard_ranking_mle_pairwise_table(fit, mle, .8)
  expect_true(all(c("MLE diff", "MLE 80% CI", "MLE p", "MLE p (similar)") %in% names(pairs)))
  expect_match(h$dashboard_ranking_mle_takeaway(mle), "80% CI")
  expect_match(h$dashboard_ranking_mle_caption(mle), "^Omnibus LRT")
  cache_calls <- 0L
  cache <- h$dashboard_history_cache(function(key) {
    cache_calls <<- cache_calls + 1L
    h$dashboard_fit_ranking_mle(key$data, key$options)
  })
  first <- cache(h$dashboard_ranking_mle_key(data, opts))
  expect_identical(cache(h$dashboard_ranking_mle_key(data, utils::modifyList(opts, list(prior_sd = 9)))), first)
  invisible(cache(h$dashboard_ranking_mle_key(data, utils::modifyList(opts, list(delta = .6)))))
  expect_identical(cache_calls, 2L)

  paired <- h$dashboard_ranking_code(data, opts, list(backend = "quadrature"),
                                    "Your data", comparison = TRUE)
  context <- new.env()
  invisible(capture.output(eval(parse(text = paired), envir = context)))
  expect_equal(context$mle$product_summary, mle$product_summary)
  expect_s3_class(context$fit, "sensbayes_ranking_fit")
  opts$prior_sd <- 0
  standalone <- h$dashboard_ranking_code(data, opts, list(), "Your data", mle_only = TRUE)
  expect_false(grepl("ranking_bayes", standalone, fixed = TRUE))
  expect_match(standalone, "ranking_mle", fixed = TRUE)
  invisible(capture.output(eval(parse(text = standalone), envir = context)))
  expect_equal(context$mle$product_summary, mle$product_summary)

  old <- options(sensBayes.dashboard_disable_ggplot2 = TRUE)
  on.exit(options(old), add = TRUE)
  dev <- dashboard_open_device(width = 358/96, height = 265/96)
  on.exit(dashboard_close_device(dev), add = TRUE)
  expect_identical(nrow(h$dashboard_plot_ranking_comparison(fit, mle, .8)), 6L)
  expect_identical(nrow(h$dashboard_plot_ranking_comparison(NULL, mle, .8)), 3L)
  labels <- paste0(sprintf("Product %02d ", 1:20), strrep("long label ", 6))
  chain <- lapply(1:19, function(i) labels[c(i, i+1L)])
  large <- sensBayes::ranking_mle(c(chain, lapply(chain, rev)),
    counts = rep(c(8, 7), each = 19), conf_level = .8)
  plot <- h$dashboard_plot_ranking_comparison(NULL, large, .8)
  expect_identical(nrow(plot), 20L)
  expect_equal(plot$position, seq_len(20L))

  if (requireNamespace("ggplot2", quietly = TRUE)) {
    options(sensBayes.dashboard_disable_ggplot2 = FALSE)
    expect_no_error(ggplot2::ggplotGrob(h$dashboard_plot_ranking_comparison(fit, mle, .8)))
    expect_no_error(ggplot2::ggplotGrob(h$dashboard_plot_ranking_comparison(NULL, mle, .8)))
  }
  hostile <- h$dashboard_parse_ranking_csv("ranking,count\n=1+1;B,12\nB;=1+1,8\n")
  options <- h$dashboard_ranking_options()
  m <- h$dashboard_fit_ranking_mle(hostile, options)
  raw <- h$dashboard_ranking_mle_export(NULL, m, .95)
  clean <- h$dashboard_sanitize_csv(raw)
  expect_true("=1+1" %in% raw$product)
  expect_true("'=1+1" %in% clean$product)
  expect_true("mle_ci_low" %in% names(clean))
})

test_that("Ranking MLE formats wide intervals from tiny CSV weights", {
  h <- dashboard_test_env()
  data <- h$dashboard_parse_ranking_csv("ranking,weight\nA;B,1e-60\nB;A,1e-60")
  opts <- h$dashboard_ranking_options()
  mle <- h$dashboard_fit_ranking_mle(data, opts)
  expect_true(mle$converged)
  pairs <- h$dashboard_ranking_mle_pairwise_table(NULL, mle, opts$level)
  expect_identical(pairs$SE, "1.25e+30")
  interval <- "-2.46e+30 to 2.46e+30"
  expect_identical(pairs[["MLE 95% CI"]], interval)
  products <- h$dashboard_ranking_mle_product_table(NULL, mle, opts$level)
  expect_identical(products[products$Product == "B", "MLE 95% CI"], interval)
})

test_that("Ranking displays standalone MLE without CmdStan and retains tier-specific snapshots", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  mle_mock <- new.env()
  mle_mock$available <- FALSE
  mle_mock$fail <- FALSE
  probes <- 0L
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) {
    probes <<- probes + 1L
    mle_mock$available
  }
  real_fit <- app$dashboard_fit_ranking
  fit <- real_fit(app$rank_presets[[1L]], app$dashboard_ranking_options(), list(backend = "quadrature"))
  app$dashboard_fit_ranking <- function(data, options, sampling) {
    if (sampling$backend == "quadrature") return(real_fit(data, options, sampling))
    if (mle_mock$fail) stop("sampler error <script>")
    fit
  }
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Three-product test", rank_level = .8)
    expect_true(rank_mle()$converged)
    expect_match(output$rank_summary, "Bayes 80% HDI", fixed = TRUE)
    expect_match(output$rank_summary, "MLE 80% CI", fixed = TRUE)
    session$setInputs(rank_dataset = "Unanimous ranking")
    expect_identical(rank_mle()$status, "separated")
    expect_match(as.character(output$rank_mle_notice$html), "was never ranked below", fixed = TRUE)
    expect_false(any(nzchar(as.character(output$rank_mle_notice_top$html))))
    session$setInputs(rank_dataset = "McKeon single gifts", rank_dependency = "free", rank_draws = 1L)
    expect_true(rank_mle()$converged)
    expect_null(rank_result())
    expect_false(rank_can_sample())
    expect_identical(probes, 0L)
    expect_match(output$rank_code, "ranking_mle")
    expect_false(grepl("ranking_bayes", output$rank_code, fixed = TRUE))
    expect_match(as.character(output$rank_prediction_heading$html), "Top predicted rankings")
    expect_match(output$rank_predictions, "Probability")
    expect_match(output$rank_used_data, "Ranking")
    for (id in c("rank_chains", "rank_warmup", "rank_seed")) {
      do.call(session$setInputs, setNames(list(NULL), id))
      expect_false(rank_can_sample())
      expect_match(output$rank_code, "ranking_mle")
    }
    session$setInputs(rank_chains = 4L, rank_warmup = 1000L, rank_seed = 42L)
    session$setInputs(rank_prior_sd = 0)
    expect_true(rank_mle()$converged)
    expect_match(as.character(output$rank_messages$html), "Contrast prior SD")
    session$setInputs(rank_prior_sd = 2.5, rank_draws = 30L, rank_level = .8)
    expect_match(as.character(output$rank_backend_prompt$html), "Install CmdStan")
    mle_mock$available <- TRUE
    session$setInputs(rank_run = 1L, rank_draws = 31L)
    paired <- output$rank_code
    expect_match(paired, "ranking_bayes")
    expect_match(paired, "ranking_mle")
    session$setInputs(rank_seed = NULL)
    expect_false(rank_can_sample())
    expect_identical(output$rank_code, paired)
    session$setInputs(rank_seed = 42L)
    session$setInputs(rank_compare_mle = FALSE)
    expect_false(rank_result()$stale)
    expect_false(grepl("ranking_mle", output$rank_code, fixed = TRUE))
    expect_match(output$rank_r_summary, "80% HDI", fixed = TRUE)
    expect_true(all(rank_export(FALSE)$hdi_level == .8))
    expect_true(all(rank_export(TRUE)$hdi_level == .8))
    session$setInputs(rank_compare_mle = TRUE, rank_level = .91, rank_reference = "item:2")
    expect_true(rank_result()$stale)
    expect_identical(output$rank_code, paired)
    expect_identical(rank_mle()$conf_level, .8)
    mle_mock$fail <- TRUE
    session$setInputs(rank_run = 2L)
    expect_match(as.character(output$rank_messages$html), "&lt;script&gt;", fixed = TRUE)
    expect_identical(output$rank_code, paired)
    mle_mock$fail <- FALSE

    session$setInputs(rank_dataset = "Subject panel (hierarchical)", rank_dependency = "free",
                      rank_hierarchy_choice = TRUE, rank_hierarchical = TRUE)
    session$setInputs(rank_run = 3L)
    expect_true(rank_result()$params$options$hierarchical)
    expect_false(rank_can_compare())
    expect_null(rank_mle())
    session$setInputs(rank_hierarchy_choice = FALSE, rank_hierarchical = FALSE)
    expect_true(rank_result()$stale)
    expect_null(rank_mle())
    expect_match(output$rank_code, "hierarchical_ranking_bayes")
    session$setInputs(rank_run = 4L)
    expect_true(rank_can_compare())
    expect_match(output$rank_code, "ranking_mle")
    session$setInputs(rank_dependency = "equal")
    expect_identical(rank_result()$params$tier, 1L)
    expect_match(as.character(output$rank_model_note$html), "repeated rankings", fixed = TRUE)
  })
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Your data", rank_source = "paste",
      rank_paste = "ranking,count\nA;B;C;<script>,5\n", rank_dependency = "free")
    expect_identical(rank_mle()$status, "separated")
    expect_null(rank_result())
    notice <- as.character(output$rank_mle_notice_top$html)
    expect_match(notice, "&lt;script&gt;", fixed = TRUE)
    expect_false(grepl("<script>", notice, fixed = TRUE))
    expect_false(any(nzchar(as.character(output$rank_mle_notice$html))))
    expect_error(output$rank_code, class = "shiny.silent.error")
  })
})


test_that("Ranking Table 3 offers a standalone MLE with CmdStan absent", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes"), envir = app)
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) FALSE
  shiny::testServer(app$server, {
    session$setInputs(rank_dataset = "Ennis & Ennis (2013) Table 3", rank_dependency = "free")
    expect_true(rank_mle()$converged)
    expect_null(rank_result())
    expect_match(as.character(output$rank_backend_prompt$html), "Install CmdStan")
    expect_match(output$rank_code, "ennis2013_table3")
    expect_match(output$rank_code, "ranking_mle")
  })
})

test_that("Ranking comparison legends and collision suffixes fit a 20-product mobile device", {
  h <- dashboard_test_env()
  labels <- c(paste0(strrep("A", 40), c("first", "second"), strrep("Z", 40)),
              sprintf("Product %02d", 3:20))
  shortened <- h$dashboard_ranking_axis_labels(labels)
  expect_match(shortened[1L], "(1)", fixed = TRUE)
  expect_match(shortened[2L], "(2)", fixed = TRUE)
  estimates <- 1:20
  mle <- list(converged = TRUE, products = labels, product_summary =
    data.frame(product = labels, estimate = estimates, ci_low = estimates - .1,
               ci_high = estimates + .1))
  fit <- list(products = labels, product_summary =
    data.frame(product = labels, mean = rev(estimates), hdi_low = rev(estimates) - .2,
               hdi_high = rev(estimates) + .2))
  dev <- dashboard_open_device(width = 358/96, height = 620/96)
  on.exit(dashboard_close_device(dev), add = TRUE)
  old <- options(sensBayes.dashboard_disable_ggplot2 = TRUE)
  on.exit(options(old), add = TRUE)
  native_legend <- graphics::legend
  native_axis <- graphics::axis
  ndc <- axis_labels <- NULL
  testthat::local_mocked_bindings(
    legend = function(...) {
      result <- native_legend(...)
      box <- result$rect
      ndc <<- graphics::grconvertY(c(box$top - box$h, box$top), from = "user", to = "ndc")
      result
    },
    axis = function(side, ..., labels = TRUE) {
      if (side == 2L && is.character(labels)) axis_labels <<- labels
      native_axis(side, ..., labels = labels)
    },
    .package = "graphics"
  )
  invisible(h$dashboard_plot_ranking_comparison(fit, mle, .8))
  expect_identical(axis_labels, rev(shortened))
  expect_true(length(ndc) == 2L && all(ndc > 0 & ndc <= 1))

  if (requireNamespace("ggplot2", quietly = TRUE)) {
    options(sensBayes.dashboard_disable_ggplot2 = FALSE)
    fig <- h$dashboard_plot_ranking_comparison(fit, mle, .8)
    built <- ggplot2::ggplot_build(fig)
    expect_identical(built$layout$panel_params[[1L]]$y$get_labels(), rev(shortened))
    grid::grid.newpage()
    grid::grid.draw(ggplot2::ggplotGrob(fig))
    grid::grid.force()
    views <- grid::grid.ls(viewports = TRUE, grobs = FALSE, print = FALSE)$name
    legend <- grep("^guide-box-top\\.", views, value = TRUE)[1L]
    expect_false(is.na(legend))
    grid::seekViewport(legend)
    y <- grid::deviceLoc(grid::unit(0, "npc"), grid::unit(c(0, 1), "npc"), valueOnly = TRUE)$y
    ndc <- y / grDevices::dev.size("in")[2L]
    expect_true(all(ndc > 0 & ndc <= 1))
  }
})

test_that("dashboard density shading uses the one-sided density at jump knots", {
  previous <- options(warn = 2)
  on.exit(options(previous), add = TRUE)
  h <- dashboard_test_env()
  prior <- prior_mixture(list(prior_uniform(-3, -2), prior_uniform(2, 3)), c(.5, .5))
  fit <- discrim_bayes(method = "twoac", data = c(40, 5, 3), dprime_prior = prior)
  keep <- fit$d_grid <= -2
  edge <- fit$d_pdf[fit$d_grid == -2][1L]
  lo <- unname(hdi(fit)[1L])
  interval <- c(lower = lo, upper = -2, estimate = fit$mean)
  expect_no_warning(band <- h$dashboard_density_band(fit$d_grid[keep], fit$d_pdf[keep], lo))
  expect_equal(band$density[band$x == -2], edge, tolerance = 1e-12)
  right <- h$dashboard_density_band(c(0, 1, 1, 2), c(0, 0, 2, 2), 1)
  expect_identical(right$density[1L], 2)

  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  args <- list(fit$d_grid, fit$d_pdf, c(min(fit$d_grid), -2), "Posterior", lo,
               interval = interval)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    expect_no_warning(figure <- do.call(h$dashboard_plot_density, args))
    area <- ggplot2::ggplot_build(figure)$data[[1L]]
    expect_equal(area$ymax[area$x == -2], edge, tolerance = 1e-12)
  }
  h$requireNamespace <- function(package, ...) FALSE
  expect_no_warning(do.call(h$dashboard_plot_density, args))
})


test_that("Panel CSV rejects stray quotes and preserves quoted text literally", {
  h <- dashboard_test_env()
  malformed <- c(
    'correct,total,panelist_id,note\n7,12,P1,5" cup\n1,12,P2,6" cup\n8,12,P3,ok',
    'correct,total,panelist_id\n7,12,a"b"c\n1,12,abc\n8,12,P3',
    'correct,total,panelist_id\n7,12,"A"x\n1,12,B'
  )
  for (csv in malformed) {
    expect_error(h$dashboard_parse_hierarchical_csv(csv), "unescaped or misplaced quote")
  }
  csv <- 'correct,total,panelist_id,note\r\n7,12,"a""b""c","5"" cup"\r\n1,12,abc,ok'
  data <- h$dashboard_parse_hierarchical_csv(csv)
  expect_identical(data$panelist_id, c('a"b"c', "abc"))
  expect_identical(data$note, c('5" cup', "ok"))
})

test_that("standalone Shiny ranking helpers provide a null fallback on older R", {
  parent <- new.env(parent = globalenv())
  parent[["%||%"]] <- function(...) stop("Base operator is unavailable.")
  h <- new.env(parent = parent)
  sys.source(system.file("shiny", "helpers.R", package = "sensBayes", mustWork = TRUE),
             envir = h)
  fit <- list(r_summary = data.frame(parameter = "r_2", mean = .4, hdi_low = .3, hdi_high = .5))
  table <- h$dashboard_ranking_mle_threshold_table(fit, NULL, .95)
  expect_identical(table$Threshold, "r_2")
  expect_identical(table[["Mean r"]], "0.40")
  expect_identical(table[["95% HDI"]], "0.30 to 0.50")
})

test_that("dashboard numeric labels suppress rounded negative zero", {
  h <- dashboard_test_env()
  expect_identical(h$dashboard_fmt_d(-0.0), "0.00")
  expect_identical(h$dashboard_fmt_d(-.004), "0.00")
  expect_identical(h$dashboard_fmt_d(-.005), "-0.01")
})

test_that("dashboard tables preserve integer columns and clear signed double zeros", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE),
             envir = app)
  data <- data.frame(n = c(10L, 11L), estimate = c(-0.0, -0.004))
  displayed <- app$dashboard_display_table(data)
  expect_identical(displayed$n, data$n)
  expect_identical(displayed$estimate, c(0.0, 0.0))
  expect_identical(1 / displayed$estimate, c(Inf, Inf))
})

test_that("uploaded Panel session IDs are preselected just as in Streamlit", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE),
             envir = app)
  app$dashboard_cmdstan_status <- function() list(available = TRUE, message = "Mock Stan")
  selected <- NULL
  app$updateSelectizeInput <- function(session, inputId, ...) {
    if (inputId == "tier2_groups") selected <<- list(...)$selected
    shiny::updateSelectizeInput(session, inputId, ...)
  }
  file <- tempfile(fileext = ".csv")
  on.exit(unlink(file), add = TRUE)
  writeLines(c("correct,total,panelist_id,session_id,batch_id",
               "3,10,A,S1,B1", "8,10,B,S2,B2"), file)
  shiny::testServer(app$server, {
    session$setInputs(tier2_dataset = "upload", tier2_csv_source = "file",
      tier2_upload = data.frame(size = file.info(file)$size, datapath = file))
    expect_identical(tier2_group_choices(), c("session_id", "batch_id"))
    expect_identical(selected, "session_id")
  })
})

dashboard_mock_ratings_fit <- function(products = c("Ref", "Test"),
                                       categories = as.character(1:5),
                                       scale_type = "standard",
                                       reference = "Ref",
                                       hierarchical = FALSE,
                                       include_ideal = FALSE) {
  n_prod <- length(products)
  n_cat <- length(categories)
  means <- ifelse(scale_type == "standard" & seq_len(n_prod) == 1L, 0, 0.4 * seq_len(n_prod))
  sds <- ifelse(scale_type == "standard" & seq_len(n_prod) == 1L, 0, 0.25)
  prod_df <- data.frame(
    product = products,
    rating_mean = 3 + 0.5 * (seq_len(n_prod) - 1L),
    mean = means, sd = sds, median = means,
    hdi_low = ifelse(sds == 0, 0, means - 0.5),
    hdi_high = ifelse(sds == 0, 0, means + 0.5),
    prob_best = rep(1 / n_prod, n_prod),
    stringsAsFactors = FALSE
  )
  k_b <- n_cat - 1L
  b_means <- -1.2 + 0.8 * (seq_len(k_b) - 1L)
  bound_df <- data.frame(
    boundary = paste0("tau_", seq_len(k_b)),
    mean = b_means, sd = rep(0.15, k_b), median = b_means,
    hdi_low = b_means - 0.3, hdi_high = b_means + 0.3,
    stringsAsFactors = FALSE
  )
  pair_rows <- list()
  if (scale_type %in% c("jar", "relative")) {
    root <- if (scale_type == "jar") "Ideal" else "Reference"
    base <- root
    if (base %in% products) base <- paste0(root, " (0)")
    suffix <- 2L
    while (base %in% products) {
      base <- sprintf("%s (0, %d)", root, suffix)
      suffix <- suffix + 1L
    }
    for (i in seq_len(n_prod)) {
      pair_rows[[length(pair_rows) + 1L]] <- data.frame(
        product_a = products[i], product_b = base,
        mean = 0.2 * i, sd = 0.2, median = 0.2 * i,
        hdi_low = -0.2 + 0.2 * (i - 1L), hdi_high = 0.6 + 0.2 * (i - 1L),
        prob_greater = if (i == 1L) 0.91 else 0.12,
        prob_similar = 0.45, prob_different = 0.55,
        stringsAsFactors = FALSE
      )
    }
  }
  if (n_prod >= 2L) {
    cm <- utils::combn(n_prod, 2L)
    for (col in seq_len(ncol(cm))) {
      pair_rows[[length(pair_rows) + 1L]] <- data.frame(
        product_a = products[cm[1L, col]], product_b = products[cm[2L, col]],
        mean = -0.35, sd = 0.2, median = -0.35,
        hdi_low = -0.75, hdi_high = 0.05,
        prob_greater = 0.22, prob_similar = 0.65, prob_different = 0.35,
        stringsAsFactors = FALSE
      )
    }
  }
  pred_df <- data.frame(
    product = rep(products, each = n_cat),
    category = rep(categories, times = n_prod),
    observed_prob = rep(1 / n_cat, n_prod * n_cat),
    predicted_prob = rep(1 / n_cat, n_prod * n_cat),
    stringsAsFactors = FALSE
  )
  ideal_df <- if (include_ideal || scale_type %in% c("jar", "relative")) {
    data.frame(
      category = categories,
      mean = rep(1 / n_cat, n_cat), sd = rep(0.02, n_cat), median = rep(1 / n_cat, n_cat),
      hdi_low = rep(max(0, 1 / n_cat - 0.05), n_cat),
      hdi_high = rep(min(1, 1 / n_cat + 0.05), n_cat),
      stringsAsFactors = FALSE
    )
  } else NULL
  tau_subj <- if (hierarchical) {
    data.frame(mean = 0.62, sd = 0.14, median = 0.60, hdi_low = 0.36, hdi_high = 0.91)
  } else NULL
  subj_df <- if (hierarchical) {
    data.frame(
      subject_id = c("01", "NA"), mean = c(-0.3, 0.3), sd = c(0.2, 0.2),
      median = c(-0.3, 0.3), hdi_low = c(-0.7, -0.1), hdi_high = c(0.1, 0.7),
      stringsAsFactors = FALSE
    )
  } else NULL
  structure(list(
    products = products, categories = categories, scale_type = scale_type,
    reference = reference, engine = "cmdstan", sampler = NULL,
    is_hierarchical = hierarchical, is_weighted_likelihood = FALSE,
    product_summary = prod_df, boundary_summary = bound_df,
    pairwise_summary = do.call(rbind, pair_rows),
    predicted_probs = pred_df, ideal_proportions = ideal_df,
    tau_subject_summary = tau_subj, subject_summary = subj_df,
    diagnostics = list(divergences = 0L, max_rhat = 1.003,
                       min_ess_bulk = 850, min_ess_tail = 780, n_chains = 4L),
    hdi_prob = 0.95, has_soft_ratings = FALSE, has_non_unit_weights = FALSE,
    unobserved_products = character()
  ), class = "sensbayes_ratings_fit")
}

test_that("Ratings presets match Python exactly and aggregate MLE presets converge", {
  h <- dashboard_test_env()
  presets <- h$dashboard_ratings_presets()
  expect_identical(names(presets), c(
    "7-point hedonic (2 products)",
    "9-point hedonic (4 products)",
    "9-point sweetness intensity (3 products)",
    "5-point JAR sweetness (single product)",
    "5-point JAR sweetness (3 formulations)",
    "5-point relative saltiness (3 products)",
    "Panelist scale usage (hierarchical)"
  ))
  expect_identical(names(h$dashboard_ratings_preset_scales), names(presets))
  expect_identical(unname(h$dashboard_ratings_preset_scales), c(
    "standard", "standard", "standard", "jar", "jar", "relative", "standard"
  ))
  expect_identical(names(h$dashboard_ratings_scales), c(
    "Hedonic or intensity", "Just-About-Right (JAR)", "Relative to reference"
  ))
  expect_identical(unname(h$dashboard_ratings_scale_names[c("standard", "jar", "relative")]),
                   names(h$dashboard_ratings_scales))
  sweet <- presets[["9-point sweetness intensity (3 products)"]]
  expect_identical(sweet$products, c("2% sucrose", "5% sucrose", "8% sucrose"))
  expect_identical(sweet$categories, as.character(1:9))
  expect_identical(sweet$counts, matrix(c(
    6L, 10L, 9L, 7L, 4L, 2L, 1L, 1L, 0L,
    1L, 2L, 5L, 8L, 10L, 7L, 4L, 2L, 1L,
    0L, 0L, 1L, 2L, 4L, 8L, 11L, 9L, 5L), nrow = 3L, byrow = TRUE))
  expect_equal(sweet$effective_trials, 120)
  salt <- presets[["5-point relative saltiness (3 products)"]]
  expect_identical(salt$products, c("30% less salt", "15% less salt", "Sea salt blend"))
  expect_identical(salt$categories, c(
    "Much less salty", "Slightly less salty", "Same as reference",
    "Slightly more salty", "Much more salty"
  ))
  expect_identical(salt$counts, matrix(c(
    14L, 19L, 12L, 4L, 1L,
    4L, 12L, 24L, 8L, 2L,
    2L, 6L, 22L, 14L, 6L), nrow = 3L, byrow = TRUE))
  expect_equal(salt$effective_trials, 150)
  expect_true(h$dashboard_validate_ratings_scale(salt, "relative"))
  expect_identical(presets[["7-point hedonic (2 products)"]]$products, c("Ref", "Test"))
  expect_equal(presets[["7-point hedonic (2 products)"]]$effective_trials, 55)
  expect_identical(presets[["5-point JAR sweetness (single product)"]]$products, "Product 1")
  expect_identical(presets[["5-point JAR sweetness (single product)"]]$categories, c(
    "Much too low", "Slightly too low", "Just about right",
    "Slightly too high", "Much too high"
  ))
  hier <- presets[["Panelist scale usage (hierarchical)"]]
  expect_identical(hier$format, "long")
  expect_identical(hier$products, c("A", "B", "C"))
  expect_identical(hier$n_categories, 5L)
  expect_identical(hier$subjects, sprintf("S%02d", 1:12))
  expect_identical(nrow(hier$frame), 108L)
  # Match Python floor-division values on first 6 and last 3 rows.
  expect_identical(hier$frame$rating[1:6], c(1L, 1L, 1L, 2L, 2L, 2L))
  expect_identical(hier$frame$product[1:6], c("A", "A", "A", "B", "B", "B"))
  expect_identical(hier$frame$subject_id[1:6], rep("S01", 6L))
  expect_identical(hier$frame$rating[106:108], c(4L, 5L, 5L))
  expect_identical(hier$frame$subject_id[106:108], rep("S12", 3L))
  for (name in names(presets)[1:6]) {
    scale <- unname(h$dashboard_ratings_preset_scales[name])
    mle <- h$dashboard_fit_ratings_mle(presets[[name]], h$dashboard_ratings_options(scale_type = scale))
    expect_true(mle$converged, info = name)
  }
})

test_that("Ratings CSV handles wide, long, blank lines, collisions, and strict rejections", {
  h <- dashboard_test_env()
  wide_csv <- paste0(
    "\ufeffproduct,Product,5,4,3\r\n",
    "\r\n",
    '"=1+1",2,4,5,3\r\n',
    "\r\n",
    '"O\'Neil <script>",4,3,2,5\r\n',
    "\r\n"
  )
  wide <- h$dashboard_parse_ratings_csv(wide_csv, scale_type = "standard")
  expect_identical(wide$format, "wide")
  expect_identical(wide$products, c("=1+1", "O'Neil <script>"))
  expect_identical(wide$categories, c("Product", "5", "4", "3"))
  prev <- h$dashboard_ratings_preview(wide)
  expect_identical(names(prev), c("Product", "Product", "5", "4", "3"))
  expect_identical(prev[[1L]][1L], "=1+1")
  expect_identical(prev[[2L]][1L], "2")

  long_csv <- paste0(
    "\ufeffproduct,rating,count,weight,subject_id\n",
    "\n",
    "A,1,2,0.5,01\nA,3,1,1,1\nB,2,3,1,NA\nB,5,0,1,S0\nB,4,2,1,01\n\n"
  )
  expect_true(h$dashboard_is_long_ratings_csv(long_csv))
  expect_false(h$dashboard_is_long_ratings_csv(wide_csv))
  long_std <- h$dashboard_parse_ratings_csv(long_csv, scale_type = "standard")
  expect_identical(long_std$n_categories, 4L)
  expect_identical(long_std$subjects, c("01", "1", "NA"))
  long_jar <- h$dashboard_parse_ratings_csv(long_csv, scale_type = "jar", n_categories = 5L)
  expect_identical(long_jar$n_categories, 5L)

  # Unicode NBSP trimming matches Python, and large/weighted previews do not overflow or over-round.
  nbsp_long <- "product\u00a0,rating,count,weight,subject_id\nA,1,2147483647,1,01\u00a0\nA\u00a0,1,2147483647,1,01\nB,2,1,1234.55,02\n"
  parsed_nbsp <- h$dashboard_parse_ratings_csv(nbsp_long, scale_type = "standard")
  expect_identical(parsed_nbsp$products, c("A", "B"))
  expect_identical(parsed_nbsp$subjects, c("01", "02"))
  prev_nbsp <- h$dashboard_ratings_preview(parsed_nbsp)
  expect_identical(prev_nbsp[["1"]][1L], "4294967294")
  expect_identical(prev_nbsp[["2"]][2L], "1234.55")
  expect_error(
    h$dashboard_parse_ratings_csv("product,1,2\nA,1,2\nA\u00a0,2,1\n"),
    "duplicate product"
  )

  invalid <- list(
    list(c(charToRaw("product,1,2\nA,1,2"), as.raw(0), charToRaw("\nB,2,1")), "standard", NULL),
    list(strrep("x", 512001L), "standard", NULL),
    list("\nproduct,1,2\nA,1,2\nB,2,1", "standard", NULL),
    list("\ufeff\ufeffproduct,1,2\nA,1,2\nB,2,1", "standard", NULL),
    list('product,1,2\n"A"x,1,2\nB,2,1', "standard", NULL),
    list('product,"1\n2",3\nA,1,2\nB,2,1', "standard", NULL),
    list('product,1,2\n"A\nB",1,2\nC,2,1', "standard", NULL),
    list("product,1,1\nA,1,2\nB,2,1", "standard", NULL),
    list("product,1,2\nA,1,2\nA,2,1", "standard", NULL),
    list("product,1,2\nA,0,0\nB,2,1", "standard", NULL),
    list("product,1,2\nA,1,2", "standard", NULL),
    list("product,1,2,3,4\nA,1,2,3,4\nB,4,3,2,1", "jar", NULL),
    list("product,rating\nA,0\nB,2", "standard", NULL),
    list("product,rating\nA,6\nB,2", "standard", 5L),
    list("product,rating\nA,1\nB,3", "jar", NULL),
    list("product,rating\nA,1\nB,3", "jar", 4L),
    list("product,rating,extra\nA,1,x\nB,2,y", "standard", NULL),
    list("product,rating,weight\nA,1,1e-999\nB,2,1", "standard", NULL),
    list("product,rating,count\nA,1,1e0\nB,2,1", "standard", NULL),
    list("product,rating,count\nA,1,2147483648\nB,2,1", "standard", NULL),
    list(paste0("product,rating\n", strrep("A,1\nB,2\n", 1001L)), "standard", 2L),
    list(paste0("product,1,2\n", paste(sprintf("P%d,1,2", 1:13), collapse = "\n")), "standard", NULL),
    list(paste0("product,rating,subject_id\n",
                paste(sprintf("A,1,S%d", 1:201), collapse = "\n"), "\nB,2,S1\n"), "standard", 2L)
  )
  for (case in invalid) {
    expect_error(h$dashboard_parse_ratings_csv(case[[1L]], case[[2L]], case[[3L]]))
  }
})

test_that("Ratings reference 'mean', zero-dust clamping, boundary alignment, and Ideal collision work", {
  h <- dashboard_test_env()
  first_mean <- h$dashboard_parse_ratings_csv("product,1,2,3\nmean,2,5,3\nTest,4,3,3\n")
  expect_false("center:mean" %in% names(h$dashboard_ratings_reference_choices(first_mean$products)))
  mle1 <- h$dashboard_fit_ratings_mle(first_mean, h$dashboard_ratings_options(reference_key = "item:0"))
  expect_true(mle1$converged)
  expect_identical(h$dashboard_format_ratings_reference(mle1$reference, "standard", mle1$products), "mean")

  second_mean <- h$dashboard_parse_ratings_csv("product,1,2,3\nRef,4,3,3\nmean,2,5,3\n")
  mle2 <- h$dashboard_fit_ratings_mle(second_mean, h$dashboard_ratings_options(reference_key = "item:1"))
  expect_true(mle2$converged)
  expect_identical(h$dashboard_format_ratings_reference(mle2$reference, "standard", mle2$products), "mean")

  dust <- mle1
  dust$product_summary$estimate <- c(-1e-15, 5e-14)
  exp_prod <- h$dashboard_ratings_product_export(NULL, dust, 0.95)
  expect_identical(exp_prod$mle_estimate, c(0, 0))
  expect_identical(1 / exp_prod$mle_estimate, c(Inf, Inf))
  expect_identical(h$dashboard_ratings_product_table(NULL, dust, 0.95)[["MLE d′"]], c("0.00", "0.00"))
  standard_fit <- dashboard_mock_ratings_fit()
  expect_true("Chance highest" %in% names(h$dashboard_ratings_product_table(standard_fit, NULL, 0.95)))
  expect_false("Chance best" %in% names(h$dashboard_ratings_product_table(standard_fit, NULL, 0.95)))
  jar_fit <- dashboard_mock_ratings_fit(scale_type = "jar", reference = NULL)
  expect_true("Closest to ideal" %in% names(h$dashboard_ratings_product_table(jar_fit, NULL, 0.95)))

  # Empty-category boundary alignment: bottom, top, and interior drops.
  bayes <- dashboard_mock_ratings_fit(
    products = c("Ref", "Test"), categories = as.character(1:5),
    scale_type = "standard", reference = "Ref"
  )
  cases <- list(
    list("product,1,2,3,4,5\nRef,0,5,8,6,4\nTest,0,8,7,5,3\n",
         c("tau_1 (1 | 2)", "tau_2 (2 | 3)", "tau_3 (3 | 4)", "tau_4 (4 | 5)"),
         c(TRUE, FALSE, FALSE, FALSE)),
    list("product,1,2,3,4,5\nRef,4,6,8,5,0\nTest,6,7,5,4,0\n",
         c("tau_1 (1 | 2)", "tau_2 (2 | 3)", "tau_3 (3 | 4)", "tau_4 (4 | 5)"),
         c(FALSE, FALSE, FALSE, TRUE)),
    list("product,1,2,3,4,5\nRef,4,7,0,6,5\nTest,7,6,0,5,3\n",
         c("tau_1 (1 | 2)", "tau_2 (2 | 3)", "tau_3 (3 | 4)", "tau_4 (4 | 5)", "MLE (2 | 4)"),
         c(FALSE, TRUE, TRUE, FALSE, FALSE))
  )
  for (case in cases) {
    d <- h$dashboard_parse_ratings_csv(case[[1L]])
    m <- suppressWarnings(h$dashboard_fit_ratings_mle(d, h$dashboard_ratings_options()))
    expect_true(m$converged)
    tab <- h$dashboard_ratings_boundary_table(bayes, m, 0.95)
    expect_identical(tab$Boundary, case[[2L]])
    expect_identical(tab$MLE == "—", case[[3L]])
    if (length(case[[2L]]) == 5L) expect_identical(tab[["Bayes mean"]][5L], "—")
  }

  # JAR products literally named "Ideal" and "Ideal (0)".
  jar_col <- h$dashboard_parse_ratings_csv(
    "product,1,2,3,4,5\nIdeal,5,12,20,10,4\nIdeal (0),3,8,22,14,6\n",
    scale_type = "jar"
  )
  mle_jar <- h$dashboard_fit_ratings_mle(jar_col, h$dashboard_ratings_options(scale_type = "jar"))
  bayes_jar <- dashboard_mock_ratings_fit(
    products = c("Ideal", "Ideal (0)"), categories = as.character(1:5),
    scale_type = "jar", reference = "ideal"
  )
  mat <- h$dashboard_ratings_superiority_matrix(bayes_jar)
  expect_identical(unname(diag(mat)), c(0.5, 0.5))
  expect_equal(mat["Ideal", "Ideal (0)"], 0.22)
  expect_equal(mat["Ideal (0)", "Ideal"], 0.78)
  paired <- h$dashboard_ratings_pairwise_export(bayes_jar, mle_jar, 0.95)
  expect_identical(nrow(paired), 3L)
  expect_equal(paired$mle_estimate[1L], mle_jar$pairwise_summary$estimate[1L])
  expect_equal(paired$mle_estimate[3L], mle_jar$pairwise_summary$estimate[3L])
  expect_false(isTRUE(all.equal(paired$mle_estimate[1L], paired$mle_estimate[3L])))
})

test_that("Ratings generated R code executes and plots render in ggplot2 and base R", {
  h <- dashboard_test_env()
  presets <- h$dashboard_ratings_presets()
  jar1 <- presets[["5-point JAR sweetness (single product)"]]
  opts_jar <- h$dashboard_ratings_options(scale_type = "jar")
  mle_jar <- h$dashboard_fit_ratings_mle(jar1, opts_jar)
  code_jar <- h$dashboard_ratings_code(jar1, opts_jar, mle_only = TRUE)
  expect_match(code_jar, 'products = "Product 1"', fixed = TRUE)
  ctx <- new.env(parent = globalenv())
  invisible(capture.output(eval(parse(text = code_jar), envir = ctx)))
  expect_identical(ctx$mle$products, "Product 1")
  expect_equal(ctx$mle$product_summary, mle_jar$product_summary)
  expect_equal(ctx$mle$ideal_proportions, mle_jar$ideal_proportions)

  hostile <- h$dashboard_parse_ratings_csv(
    'product,rating,subject_id\n"=1+1",1,01\n"=1+1",3,NA\n"O\'Neil <script>",2,01\n"O\'Neil <script>",4,NA\n',
    scale_type = "standard", n_categories = 4L
  )
  opts_std <- h$dashboard_ratings_options()
  mle_h <- h$dashboard_fit_ratings_mle(hostile, opts_std)
  code_h <- h$dashboard_ratings_code(hostile, opts_std, mle_only = TRUE)
  ctx_h <- new.env(parent = globalenv())
  invisible(capture.output(eval(parse(text = code_h), envir = ctx_h)))
  expect_equal(ctx_h$mle$product_summary, mle_h$product_summary)
  clean <- h$dashboard_sanitize_csv(h$dashboard_ratings_product_export(NULL, mle_h, 0.95))
  expect_true("'=1+1" %in% clean$product)

  bayes_code <- h$dashboard_ratings_code(jar1, opts_jar, list(chains = 2L, iter_warmup = 50L, iter_sampling = 50L),
                                         comparison = TRUE)
  expect_no_error(parse(text = bayes_code))
  expect_match(bayes_code, "prior_half_normal", fixed = TRUE)
  expect_match(bayes_code, "ratings_mle", fixed = TRUE)

  hier <- presets[["Panelist scale usage (hierarchical)"]]
  hier_code <- h$dashboard_ratings_code(hier, h$dashboard_ratings_options(hierarchical = TRUE),
                                        list(chains = 2L, iter_warmup = 50L, iter_sampling = 50L))
  expect_no_error(parse(text = hier_code))
  expect_match(hier_code, "hierarchical_ratings_bayes", fixed = TRUE)
  expect_false(grepl("ratings_mle", hier_code, fixed = TRUE))

  bayes_fit <- dashboard_mock_ratings_fit(
    products = c("=1+1", "O'Neil <script>"),
    categories = h$dashboard_ratings_jar_cats,
    scale_type = "jar", reference = "ideal", hierarchical = TRUE
  )
  dev <- dashboard_open_device()
  on.exit(dashboard_close_device(dev), add = TRUE)
  for (disable_gg in c(FALSE, TRUE)) {
    if (!disable_gg && !requireNamespace("ggplot2", quietly = TRUE)) next
    old <- options(sensBayes.dashboard_disable_ggplot2 = disable_gg)
    expect_no_error(h$dashboard_plot_ratings_forest(bayes_fit, NULL, 0.5, 0.95))
    expect_no_error(h$dashboard_plot_ratings_forest(NULL, mle_jar, 0.5, 0.95))
    expect_no_error(h$dashboard_plot_ratings_prob_best(bayes_fit))
    expect_no_error(h$dashboard_plot_ratings_ideal(bayes_fit, NULL))
    expect_no_error(h$dashboard_plot_ratings_ideal(NULL, mle_jar))
    sup <- h$dashboard_plot_ratings_superiority(bayes_fit)
    if (disable_gg) expect_gte(min(sup$contrast), 4.58)
    options(old)
  }
})

test_that("Ratings testServer runs standalone MLE, handles JAR/separation, and freezes Bayesian snapshots", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes", mustWork = TRUE), envir = app)
  ui_html <- as.character(app$ui)
  expect_lt(regexpr(">Ratings<", ui_html, fixed = TRUE)[1L],
            regexpr(">Ranking<", ui_html, fixed = TRUE)[1L])

  mock <- new.env()
  mock$available <- FALSE
  mock$fail <- FALSE
  mock$calls <- 0L
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock")
  app$dashboard_ranking_cmdstan_status <- function(...) mock$available
  app$dashboard_fit_ratings <- function(data, options, sampling) {
    mock$calls <- mock$calls + 1L
    if (mock$fail) stop("sampler <script> failed")
    warning("mock ratings warning")
    dashboard_mock_ratings_fit(
      products = data$products, categories = data$categories,
      scale_type = options$scale_type,
      reference = if (options$scale_type == "jar") "ideal" else data$products[1L],
      hierarchical = options$hierarchical
    )
  }

  shiny::testServer(app$server, {
    session$setInputs(rat_dataset = "7-point hedonic (2 products)", rat_scale = "standard",
                      rat_delta = 0.5, rat_level = 0.95, rat_compare_mle = TRUE)
    expect_true(rat_mle()$converged)
    expect_null(rat_result())
    expect_match(as.character(output$rat_backend_prompt$html), "Install CmdStan", fixed = TRUE)
    expect_match(output$rat_code, "ratings_mle", fixed = TRUE)
    expect_false(grepl("ratings_bayes", output$rat_code, fixed = TRUE))

    session$setInputs(rat_dataset = "5-point JAR sweetness (single product)", rat_scale = "jar")
    expect_true(rat_mle()$converged)
    expect_true(output$rat_show_ideal)
    expect_match(output$rat_code, 'products = "Product 1"', fixed = TRUE)

    session$setInputs(rat_dataset = "Panelist scale usage (hierarchical)", rat_scale = "standard")
    expect_true(rat_hierarchical())
    expect_false(rat_can_compare())
    expect_null(rat_mle())
    expect_match(as.character(output$rat_model_note$html), "applies to aggregate ratings", fixed = TRUE)
    session$setInputs(rat_hierarchical = FALSE, rat_hierarchy_choice = FALSE)
    expect_true(rat_mle()$converged)
    expect_match(as.character(output$rat_model_note$html), "repeated ratings", fixed = TRUE)

    session$setInputs(rat_dataset = "Your data", rat_source = "paste",
                      rat_paste = "product,1,2,3\nRef,10,0,0\n<script>,0,0,10\n",
                      rat_scale = "standard")
    expect_false(rat_mle()$converged)
    notice <- as.character(output$rat_mle_notice_top$html)
    expect_match(notice, "&lt;script&gt;", fixed = TRUE)
    expect_false(grepl("<script>", notice, fixed = TRUE))

    # Collision-free active data HTML with category literally named "Product"
    session$setInputs(rat_paste = "product,Product,5,4,3\nRef,2,4,5,3\nTest,4,3,2,5\n")
    expect_true(rat_mle()$converged)
    used_html <- as.character(output$rat_used_data$html)
    expect_equal(length(gregexpr("<th>Product</th>", used_html, fixed = TRUE)[[1L]]), 2L)

    # Bayesian snapshot lifecycle
    mock$available <- TRUE
    session$setInputs(rat_dataset = "7-point hedonic (2 products)", rat_scale = "standard",
                      rat_draws = 100L, rat_run = 1L)
    expect_identical(mock$calls, 1L)
    expect_true(output$rat_show_prob_best)
    expect_true(output$rat_show_superiority)
    paired_code <- output$rat_code
    expect_match(paired_code, "ratings_bayes", fixed = TRUE)
    expect_match(paired_code, "ratings_mle", fixed = TRUE)
    session$setInputs(rat_compare_mle = FALSE)
    expect_false(rat_result()$stale)
    expect_false(grepl("ratings_mle", output$rat_code, fixed = TRUE))
    session$setInputs(rat_compare_mle = TRUE, rat_draws = 200L)
    expect_true(rat_result()$stale)
    expect_identical(output$rat_code, paired_code)
    mock$fail <- TRUE
    session$setInputs(rat_run = 2L)
    expect_match(as.character(output$rat_messages$html), "&lt;script&gt;", fixed = TRUE)
    expect_identical(output$rat_code, paired_code)

    mock$fail <- FALSE
    session$setInputs(rat_dataset = "Panelist scale usage (hierarchical)", rat_scale = "standard",
                      rat_hierarchical = TRUE, rat_hierarchy_choice = TRUE, rat_run = 3L)
    expect_true(rat_result()$fit$is_hierarchical)
    expect_match(as.character(output$rat_predicted_heading$html),
                 "population-marginal predicted category probabilities", fixed = TRUE)
    expect_match(output$rat_code, "hierarchical_ratings_bayes", fixed = TRUE)
    expect_false(grepl("ratings_mle", output$rat_code, fixed = TRUE))
  })
})

test_that("Ratings preview preserves small positive weights and codegen preserves digits17 weights", {
  h <- dashboard_test_env()
  small_csv <- "product,rating,weight\nA,1,0.00001\nA,2,0.00001\nB,1,0.00001\nB,2,0.00001\n"
  small <- h$dashboard_parse_ratings_csv(small_csv, scale_type = "standard")
  expect_equal(unname(small$active_matrix[1L, 1L]), 1e-5)
  prev <- h$dashboard_ratings_preview(small)
  expect_identical(prev[["1"]][1L], "1e-05")
  expect_identical(prev[["2"]][2L], "1e-05")

  near_unit_csv <- "product,rating,weight\nA,1,1.0000000000000002\nA,2,1\nB,1,1\nB,2,1\n"
  near_unit <- h$dashboard_parse_ratings_csv(near_unit_csv, scale_type = "standard")
  opts <- h$dashboard_ratings_options(scale_type = "standard")
  mle <- NULL
  expect_warning(mle <- h$dashboard_fit_ratings_mle(near_unit, opts), "pseudo-likelihood")
  expect_true(mle$is_weighted_likelihood)
  code <- h$dashboard_ratings_code(near_unit, opts, mle_only = TRUE)
  ctx <- new.env(parent = globalenv())
  expect_warning(
    invisible(capture.output(eval(parse(text = code), envir = ctx))),
    "pseudo-likelihood"
  )
  expect_identical(ctx$data$weight, near_unit$frame$weight)
  expect_true(ctx$mle$is_weighted_likelihood)
  expect_identical(h$dashboard_code_value(0.1), "0.1")

  expect_identical(
    h$dashboard_format_ratings_reference("ideal", "jar", c("Ideal", "Ideal (0)")),
    "Ideal at d′ = 0"
  )
  expect_identical(
    h$dashboard_format_ratings_reference("reference", "relative", c("Reference")),
    "Reference at d′ = 0"
  )
})


test_that("history calibration controls track the active archive and planning protocol", {
  skip_on_cran()
  skip_if_not_installed("shiny")
  skip_if_not_installed("bslib")
  app <- new.env(parent = globalenv())
  sys.source(system.file("shiny", "app.R", package = "sensBayes"), envir = app)
  app$dashboard_cmdstan_status <- function(...) list(available = FALSE, message = "Mock panel")
  app$dashboard_ranking_cmdstan_status <- function(...) FALSE
  shiny::testServer(app$server, {
    session$setInputs(hist_preset = "Consistent category", hist_method = "tetrad",
                      hist_n = 31, hist_k = 16, hist_rope = 1.5, hist_hdi = .95)
    expect_length(history_noise_protocols(), 0)
    session$setInputs(hist_method = "triangle")
    expect_identical(history_noise_protocols(), c("tetrad", "triangle"))
    expect_match(output$hist_protocol_note$html, "Equal perceptual noise across protocols")
    change_noise <- function(method, value) {
      do.call(session$setInputs, stats::setNames(list(value), history_noise_id(method)))
    }
    change_noise("triangle", 1.2)
    expect_match(output$hist_protocol_note$html, "Past tests are adjusted")
    expect_match(output$hist_code, "target_method")
    result <- new.env()
    withCallingHandlers(invisible(capture.output(eval(parse(text = output$hist_code), envir = result))),
      warning = function(w) {
        if (grepl("Historical mixture l1_error", conditionMessage(w), fixed = TRUE)) {
          invokeRestart("muffleWarning")
        }
      })
    expect_equal(result$history$map_summary, history_fit()$value$map_summary)
    expect_equal(result$conflict, history_analysis()$value$conflict)
    change_noise("tetrad", 1.2)
    expect_null(history_noise())
    expect_false(grepl("protocol_noise", output$hist_code, fixed = TRUE))
    change_noise("tetrad", 1)
    session$setInputs(assurance_method = "triangle",
                      assurance_prior_family = "Consistent category (synthetic)",
                      assurance_criterion = "difference", assurance_design_enabled = FALSE,
                      assurance_point = 1.5, assurance_min = 10, assurance_max = 12,
                      assurance_target = 0.8, assurance_rope = 0.5,
                      assurance_threshold = 0.95, assurance_width = 1.2,
                      assurance_hdi = 0.95, assurance_run = 1)
    expect_identical(planning_prior("assurance_prior", TRUE)$history_target_method, "triangle")
    expect_match(output$assurance_note, "adjusted to the Triangle scale.*Priors and protocols")
    session$setInputs(assurance_method = "hexad", assurance_run = 2)
    expect_null(planning_prior("assurance_prior", TRUE)$history_target_method)
    expect_match(output$assurance_note, "choose Hexad in Priors and protocols")
    change_noise("triangle", NA_real_)
    expect_false(history_noise_state()$valid)
    expect_match(output$hist_noise_error$html, "Choose noise values from 0.25 to 4.")
    change_noise("triangle", 1.2)
    expect_true(history_noise_state()$valid)
    session$setInputs(hist_preset = "Your data", hist_paste = app$dashboard_history_sample)
    expect_null(history_noise())
    change_noise("tetrad", 1.2)
    expect_false(is.null(history_noise()))
    session$setInputs(hist_paste = sub("12,30,Triangle", "13,30,Triangle",
                                      app$dashboard_history_sample, fixed = TRUE))
    expect_null(history_noise())
    expect_length(history_analysis()$messages, 0)
    session$setInputs(hist_method = "duotrio")
    change_noise("duotrio", 1.2)
    session$setInputs(assurance_method = "triangle",
                      assurance_prior_family = "Your past tests")
    unadjusted <- planning_prior("assurance_prior", TRUE)
    expect_null(unadjusted$history_target_method)
    expect_false(isTRUE(unadjusted$history_noise_calibrated))
    change_noise("tetrad", 1.2)
    planned <- planning_prior("assurance_prior", TRUE)
    expect_identical(planned$history_target_method, "triangle")
    expect_true(planned$history_noise_calibrated)
  })
})
