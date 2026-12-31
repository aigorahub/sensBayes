test_that("Held-Karp matches enumeration through size 6 and supports size 12", {
  set.seed(182)
  for (t in 2:6) {
    mu <- rnorm(t)
    steps <- rexp(t - 1L)
    steps <- steps / sum(steps)
    paths <- sensBayes:::.ranking_permutations(t)
    terms <- apply(paths, 1L, function(path) {
      prod(pnorm(diff(mu[path]) / sqrt(2 * steps + 1e-30)))
    })
    expect_lt(abs(ranking_log_z(mu, steps) - log(sum(terms))), 1e-13)
  }
  for (t in c(10L, 12L)) {
    expect_lt(abs(ranking_log_z(rep(0, t), rep(1 / (t - 1), t - 1L)) -
                    (lfactorial(t) - (t - 1) * log(2))), 1e-13)
    expect_error(ranking_probs(rep(0, t)), "permutation=")
    ans <- ranking_probs(seq(-1000, 1000, length.out = t), permutation = t:1L)
    expect_true(is.finite(ans$log_probs[1L]) && ans$log_probs[1L] < -10000)
  }
  expect_error(ranking_probs(rep(0, 13)), "2 through 12")
})

test_that("Helmert and 2-AFC probability use the signed contrast", {
  for (m in c(2L, 3L, 7L)) {
    q <- sensBayes:::.ranking_helmert(m)
    expect_equal(crossprod(q), diag(m - 1L), tolerance = 1e-14)
    expect_equal(tcrossprod(q), diag(m) - 1/m, tolerance = 1e-14)
    expect_lt(max(abs(colSums(q))), 1e-14)
  }
  for (d in c(-8, -1, 0, .5, 1, 8)) {
    expect_equal(ranking_probs(c(0, d))$probs[1L], pnorm(d / sqrt(2)), tolerance = 1e-14)
    expect_equal(ranking_probs(c(0, d), order = "high_to_low")$probs[2L],
                 pnorm(d / sqrt(2)), tolerance = 1e-14)
  }
})

test_that("weighted compression, validation, and zero rows have canonical behavior", {
  p <- c("a", "b", "c")
  soft <- list(items = rev(p), permutations = list(p, rev(p)), probs = c(.2, .8),
               weight = 2.5)
  data <- sensBayes:::.ranking_prepare(list(p, rev(p)), c(3, 2), c(1.3, 1), list(soft),
                                       p, NULL, "equal", "low_to_high")
  expect_length(data$groups, 1L)
  mu <- matrix(c(.3, .25, .7), 1L)
  oracle <- ranking_probs(drop(mu))$log_probs
  expected <- (3 * 1.3 + .2 * 2.5) * oracle[1L] + (2 + .8 * 2.5) * oracle[6L]
  expect_lt(abs(sensBayes:::.ranking_core_ll(mu, data) - expected), 1e-13)
  expect_error(ranking_bayes(list(c("a", "a"))), "Duplicate")
  invalid <- soft
  invalid$probs <- c(.1, .8)
  expect_error(ranking_bayes(soft_pmfs = list(invalid)), "sum to 1")
  invalid <- soft
  invalid$permutations[[1L]] <- p[1:2]
  expect_error(ranking_bayes(soft_pmfs = list(invalid)), "full presented block")
  expect_error(ranking_bayes(list(p), weights = 0), "positive effective")
  expect_error(ranking_bayes(list(p), counts = 12, weights = 1e308), "overflows")
  expect_error(ranking_bayes(list(p, p[1:2]), dependency = "free"), "uniform active block")
  expect_error(ranking_bayes(list(c("mean", "b")), reference = "mean"), "ambiguous")
  expect_error(hierarchical_ranking_bayes(list(p, p), c("S1", "S2"), counts = c(1, 0)),
               "two active subjects")
  expect_error(ranking_bayes(list(p), order = "desc"), "order")
  soft$weight <- 0
  base <- ranking_bayes(list(p[1:2]), counts = 10)
  zero <- ranking_bayes(list(c("z", "a", "b"), p[1:2]), counts = c(0, 10), soft_pmfs = list(soft))
  expect_identical(zero, base)
  expect_equal(summary(base), base$product_summary)
  expect_output(print(base), "Bayesian Thurstonian ranking")
  active <- ranking_bayes(soft_pmfs = list(list(items = p[1:2],
                                               permutations = list(p[1:2]), probs = 1)))
  expect_true(active$is_weighted_likelihood)
})

test_that("published fixtures preserve counts and fixed-input normalizers", {
  table <- ennis2013_table3()
  gift <- mckeon_gifts()
  expect_equal(sum(table$counts), 1000)
  expect_equal(sum(gift$counts), 178)
  expect_equal(dim(unique(table$rankings)), c(24, 4))
  expect_equal(dim(unique(gift$rankings)), c(24, 4))
  expect_identical(table$rankings[1L, ], c("4", "3", "2", "1"))
  expect_identical(gift$rankings[2L, ], c("3", "4", "2", "1"))
  for (case in list(
    list(mu = c(0, .2, .5, .75), r = c(0, .4, .7, 1), z = 2.461756180450),
    list(mu = c(0, .199, .498, .749), r = c(0, .399, .7, 1), z = 2.463607810519),
    list(mu = c(0, .309, .247, -.09), r = c(0, .16, .339, 1), z = 2.718976850108)
  )) {
    expect_lt(abs(exp(ranking_log_z(case$mu, diff(case$r))) - case$z), 1e-12)
  }
})

test_that("conditioned M=2 agrees with the twoafc evidence and refined interval", {
  scale <- 2.5
  for (kn in list(c(20L, 30L), c(30L, 30L), c(100L, 100L))) {
    k <- kn[1L]
    n <- kn[2L]
    expect_warning(legacy <- discrim_bayes(k, n, method = "twoafc",
                                          dprime_prior = prior_half_normal(scale),
                                          dprime_bounds = c(0, 8)), "excluded|outside")
    bounded <- sensBayes:::.ranking_m2(k, n - k, scale, NULL, bounds = c(0, 8))
    signed <- sensBayes:::.ranking_m2(k, n - k, scale, NULL)
    refined <- sensBayes:::.ranking_m2(k, n - k, scale, NULL, refinement = 2L, expansion = 1.5)
    tab <- sensBayes:::.ranking_interval(bounded, .95)
    expect_lt(abs(tab["mean"] - legacy$mean), 1e-12)
    expect_lt(abs(tab["sd"] - legacy$sd), 1e-12)
    expect_lt(abs(tab["median"] - legacy$median), 1e-5)
    expect_lt(max(abs(tab[c("hdi_low", "hdi_high")] - legacy$hdi_95)), 5e-5)
    expect_lt(abs(bounded$evidence + lchoose(n, k) + log(2) - legacy$log_marginal_likelihood),
              1e-12)
    expect_lt(abs(signed$evidence - refined$evidence), 1e-12)

    f <- function(x) {
      z <- x / sqrt(2)
      exp(-(x/scale)^2/2 + k * pnorm(z, log.p = TRUE) + (n-k) * pnorm(-z, log.p = TRUE))
    }
    total <- integrate(f, 0, 8, rel.tol = 1e-13)$value
    q <- function(p) {
      if (p <= 0) return(0)
      if (p >= 1) return(8)
      uniroot(function(x) integrate(f, 0, x, rel.tol = 1e-13)$value - p * total,
             c(0, 8), tol = 1e-13)$root
    }
    equality <- function(mass) f(q(mass)) - f(q(mass + .95))
    mass <- if (equality(0) >= 0) 0 else uniroot(equality, c(0, .05), tol = 1e-14)$root
    expect_lt(max(abs(tab[c("median", "hdi_low", "hdi_high")] -
                        c(q(.5), q(mass), q(mass + .95)))), 1e-8)
  }
})

test_that("M=3 cones and rotated marginals converge on wide-prior witnesses", {
  skip_on_cran()
  prep <- sensBayes:::.ranking_prepare
  fit <- sensBayes:::.ranking_quadrature
  p <- c("a", "b", "c")
  paths <- sensBayes:::.ranking_permutations(3L)
  cases <- list(
    symmetry = list(paths, rep(1, 6), 2.5),
    interior = list(paths, c(17, 29, 9, 2, 7, 22), 2.5),
    sep50 = list(matrix(1:3, 1L), 50, 5),
    sep1000 = list(matrix(1:3, 1L), 1000, 5),
    isolated = list(matrix(1:2, 1L), 1000, 2.5),
    bridge = list(matrix(1:2, 1L), 1000, 2.5)
  )
  for (key in names(cases)) {
    fixture <- cases[[key]]
    rows <- matrix(p[fixture[[1L]]], nrow(fixture[[1L]]))
    soft <- if (key == "bridge") list(list(items = p[2:3], permutations = list(p[2:3]),
                                           probs = 1, weight = 1e-12))
    if (key == "isolated") {
      expect_warning(data <- prep(rows, fixture[[2L]], NULL, soft, p, NULL, "equal",
                                   "low_to_high"), "Disconnected")
    } else {
      data <- prep(rows, fixture[[2L]], NULL, soft, p, NULL, "equal", "low_to_high")
    }
    coarse <- fit(data, fixture[[3L]], .3, .95)
    fine <- fit(data, fixture[[3L]], .3, .95, refinement = 2L, expansion = 1.5)
    if (key == "symmetry") expect_lt(max(abs(coarse$rank_probabilities - 1/3)), 1e-12)
    expect_lt(abs(coarse$log_marginal_likelihood - fine$log_marginal_likelihood), 1e-6)
    expect_lt(max(abs(coarse$rank_probabilities - fine$rank_probabilities)), 1e-6)
    for (tab in c("product_summary", "pairwise_summary")) {
      numeric <- intersect(names(coarse[[tab]]),
                           c("mean", "sd", "prob_best", "prob_greater", "prob_similar",
                             "prob_different"))
      expect_lt(max(abs(as.matrix(coarse[[tab]][numeric]) - as.matrix(fine[[tab]][numeric]))), 1e-6)
      interval <- c("median", "hdi_low", "hdi_high")
      expect_lt(max(abs(as.matrix(coarse[[tab]][interval]) - as.matrix(fine[[tab]][interval]))), 1e-5)
    }
  }
})

test_that("ranking validates labels, soft keys, sampling controls and reference names", {
  ab <- c("a", "b")
  expect_error(ranking_bayes(data.frame(low = "a", high = "b")), "matrix")
  expect_error(ranking_bayes(list(c("a", " \t"))), "blank")
  expect_error(hierarchical_ranking_bayes(list(ab, ab), subject_id = c("S1", " ")), "blank")
  expect_error(ranking_bayes(list(ab), seed = -1), "seed")
  expect_error(ranking_bayes(list(ab), refresh = 1.5), "refresh")
  expect_error(ranking_bayes(list(c("mean","b")), reference = c(named = "mean")), "ambiguous")
  expect_error(ranking_bayes(list(c("mean","b")), reference = factor("mean")), "ambiguous")
  expect_identical(ranking_bayes(list(ab), reference = c(named = "mean"))$reference, "mean")
  for (key in c("weights", "item", "prob")) {
    soft <- list(items = ab, permutations = list(ab), probs = 1)
    soft[[key]] <- 1
    expect_error(ranking_bayes(soft_pmfs = list(soft)), "Unknown.*keys")
  }
  data <- sensBayes:::.ranking_prepare(
    list(ab, ab), NULL, NULL,
    list(list(items = ab, permutations = list(ab), probs = 1, subject_id = factor("S1"))),
    NULL, NULL, "equal", "low_to_high", TRUE, factor(c("S1","S2"))
  )
  expect_identical(data$subjects, c("S1","S2"))

  extreme <- c(-2000000000L, 2000000000L)
  expect_equal(ranking_log_z(extreme, 1), 0)
  expect_equal(ranking_probs(extreme)$probs, c(1,0))
  fit <- ranking_bayes(list(c("b","c"), c("a","c"), c("a","b","c")), products=c("a","b","c"))
  blocks <- unique(vapply(fit$predicted_probs$block, paste0, collapse="", FUN.VALUE=""))
  expect_identical(blocks, c("abc","ac","bc"))
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_silent(plot(fit, xlim = c(-4, 4)))
})

test_that("Stan diagnostics keep actual chain layout and flag stuck or single chains", {
  prep <- sensBayes:::.ranking_prepare
  report <- sensBayes:::.ranking_stan_report
  data <- prep(list(c("a","b")), NULL, NULL, NULL, NULL, NULL, "equal", "low_to_high")
  make_draws <- function(draws) {
    dimnames(draws) <- list(NULL, NULL, "z[1]")
    posterior::as_draws_array(draws)
  }
  set.seed(163)
  raw <- make_draws(array(c(rnorm(160), rnorm(160) + 1.5), c(160L, 2L, 1L)))
  notes <- character()
  fit <- withCallingHandlers(
    report(data, raw, 0L, 3L, NULL, .95),
    warning = function(e) {
      notes <<- c(notes, conditionMessage(e))
      invokeRestart("muffleWarning")
    }
  )
  expect_true(any(grepl("returned 2 of 3 requested chains", notes, fixed = TRUE)))
  expect_true(any(grepl("MCMC diagnostics:", notes, fixed = TRUE)))
  diag <- fit$diagnostics$summary_table
  expect_equal(diag$rhat[diag$variable == "z[1]"], posterior::rhat(unclass(raw)[, , 1L]), tolerance = 1e-12)
  expect_equal(diag$rhat[diag$variable == "mu[2]"],
               posterior::rhat(sqrt(2) * unclass(raw)[, , 1L]), tolerance = 1e-12)
  expect_true("mcse_sd" %in% names(diag))

  stuck <- make_draws(array(0, c(160L, 2L, 1L)))
  expect_warning(fit <- report(data, stuck, 0L, 2L, NULL, .95), "R-hat is undefined")
  expect_true(all(c("z[1]", "mu[2]") %in% fit$diagnostics$summary_table$variable))
  expect_true(is.na(fit$diagnostics$max_rhat_all))
  single <- make_draws(array(rnorm(160), c(160L, 1L, 1L)))
  expect_warning(report(data, single, 0L, 1L, NULL, .95), "R-hat is undefined")
})

test_that("the isolated-product cone ridge matches exact evidence and its rotated marginals", {
  skip_on_cran()
  p <- c("a","b","c")
  expect_warning(
    data <- sensBayes:::.ranking_prepare(list(p[1:2], p[2:1]), c(8000,2000), NULL, NULL,
                                         p, NULL, "equal", "low_to_high"),
    "Disconnected"
  )
  fit <- sensBayes:::.ranking_quadrature(data, 2.5, NULL, .95)
  expect_lt(abs(fit$rank_probabilities["c", "2"] - .2165804781), 1e-6)
  expect_lt(abs(fit$log_marginal_likelihood + 5008.955670869), 1e-6)
  posterior <- function(z) {
    sensBayes:::.ranking_core_ll(z %*% t(data$q), data) - log(pi * 2.5^2) - rowSums(z*z) / 2.5^2
  }
  prior_sd <- 2.5 / sqrt(2)
  location <- sensBayes:::.ranking_mode(posterior, prior_sd)
  for (i in 2:3) {
    margin <- sensBayes:::.ranking_axis(
      posterior, location$mode, location$cov, data$q[i, ] - data$q[1, ],
      prior_sd, NULL, 1L, 1, data$q
    )
    expect_lt(abs(margin$evidence - fit$log_marginal_likelihood), 1e-6)
  }
})

test_that("diffuse priors and concentrated ordering lines converge with fourfold refinement", {
  skip_on_cran()
  data <- sensBayes:::.ranking_prepare(list(c("a","b","c")), 1, NULL, NULL,
                                       NULL, NULL, "equal", "low_to_high")
  for (scenario in list(c(60, 1), c(100, 1), c(10, 500))) {
    scale <- scenario[1L]
    count <- scenario[2L]
    data$groups[[1L]]$weight <- count
    data$groups[[1L]]$mass[] <- count
    fit <- sensBayes:::.ranking_quadrature(data, scale, .3, .95)
    fine <- sensBayes:::.ranking_quadrature(data, scale, .3, .95, refinement = 4L)
    for (tab in c("product_summary", "pairwise_summary")) {
      columns <- intersect(names(fit[[tab]]), c("mean", "sd", "prob_greater",
                                                 "prob_similar", "prob_different"))
      expect_lt(max(abs(as.matrix(fit[[tab]][columns]) - as.matrix(fine[[tab]][columns]))), 1e-6)
      intervals <- c("median", "hdi_low", "hdi_high")
      expect_lt(max(abs(as.matrix(fit[[tab]][intervals]) - as.matrix(fine[[tab]][intervals]))), 1e-5)
    }
    expect_lt(max(abs(fit$predicted_probs$probability - fine$predicted_probs$probability)), 1e-6)
  }
})


test_that("quadrature preserves ordinary three-product geometry", {
  skip_on_cran()
  paths <- c("abc", "acb", "bac", "bca", "cab", "cba")
  pairs <- c("ab", "ba", "ac", "ca", "bc", "cb")
  cases <- list(
    list(paths, c(20, 14, 9, 7, 6, 4)),
    list(paths, c(112, 65, 43, 40, 23, 17)),
    list(c(paths, pairs), c(58, 42, 26, 21, 19, 14, 35, 15, 26, 14, 19, 11)),
    list(paths[1L], 300)
  )
  assert_no_doubling <- TRUE
  original_convergence <- sensBayes:::.ranking_outer_converged
  axis_calls <- 0L
  original_axis <- sensBayes:::.ranking_axis
  original_cuts <- sensBayes:::.ranking_transition_cuts
  testthat::local_mocked_bindings(
    .ranking_axis = function(...) {
      axis_calls <<- axis_calls + 1L
      original_axis(...)
    },
    .ranking_outer_converged = function(...) {
      if (assert_no_doubling) stop("The ordinary base geometry already agrees")
      original_convergence(...)
    },
    .ranking_transition_cuts = function(...) {
      result <- original_cuts(...)
      expect_length(result$cuts, 0L)
      result
    },
    .package = "sensBayes"
  )
  numeric_columns <- function(table) {
    if (is.data.frame(table)) as.matrix(table[vapply(table, is.numeric, logical(1L))]) else table
  }
  for (case in seq_along(cases)) {
    assert_no_doubling <- case < length(cases)
    rows <- strsplit(cases[[case]][[1L]], "")
    data <- sensBayes:::.ranking_prepare(rows, cases[[case]][[2L]], NULL, NULL,
                                         NULL, NULL, "equal", "low_to_high")
    axis_calls <- 0L
    fit <- sensBayes:::.ranking_quadrature(data, 2.5, .3, .95)
    expect_identical(axis_calls, 3L)
    axis_calls <- 0L
    fine <- sensBayes:::.ranking_quadrature(data, 2.5, .3, .95, refinement = 4L)
    expect_identical(axis_calls, 3L)
    expect_lte(abs(fit$log_marginal_likelihood - fine$log_marginal_likelihood), 1e-7)
    for (name in c("product_summary", "pairwise_summary", "rank_probabilities", "predicted_probs")) {
      expect_lte(max(abs(numeric_columns(fit[[name]]) - numeric_columns(fine[[name]]))), 1e-7)
    }
  }
})

test_that("isolated M=3 comparisons match signed M=2 at high counts", {
  skip_on_cran()
  ab <- c("a", "b")
  rankings <- list(ab, rev(ab))
  prior <- prior_normal(0, 60)
  cases <- list(
    list(counts = c(1e4, 0), expected = c(51.39237686273, 35.19578642104, -0.768230110524)),
    list(counts = c(1e6, 0), expected = c(52.33444387684, 34.94290419066, -0.788834382892)),
    list(counts = rep(.Machine$integer.max, 2L), expected = c(0, 2.70454994e-5, NA))
  )
  extract <- function(fit) c(fit$product_summary$mean[2L], fit$product_summary$sd[2L],
                             fit$log_marginal_likelihood)
  for (case in cases) {
    pair <- ranking_bayes(rankings, counts = case$counts, dprime_prior = prior, delta = .3)
    expect_warning(
      triple <- ranking_bayes(rankings, products = c("a", "b", "c"),
                              counts = case$counts, dprime_prior = prior, delta = .3),
      "Disconnected"
    )
    expect_lt(max(abs(extract(triple) - extract(pair))), 1e-6)
    expect_lt(max(abs(extract(triple) - case$expected), na.rm = TRUE), 1e-6)
  }
})


test_that("balanced INT32_MAX complete ranking counts resolve narrow cone corners", {
  skip_on_cran()
  abc <- letters[1:3]
  fit <- ranking_bayes(list(abc, rev(abc)), counts = rep(.Machine$integer.max, 2L), delta = .3)
  expect_lt(max(abs(fit$product_summary$mean)), 1e-8)
  expect_lt(abs(fit$product_summary$sd[3L] - .00562722), 1e-7)
  expect_gt(fit$rank_probabilities[2L, 1L], .001)
  expect_lt(fit$rank_probabilities[2L, 1L], .002)
})

test_that("signed M=2 fits center diffuse and INT32_MAX likelihoods and preserve tails", {
  ab <- c("a","b")
  ba <- rev(ab)
  fit <- ranking_bayes(list(ab), dprime_prior = prior_normal(0, 1000))
  expect_lt(abs(fit$log_marginal_likelihood + log(2)), 1e-12)
  expect_lt(abs(fit$product_summary$mean[2L] - 797.88376292), 1e-6)
  heavy <- ranking_bayes(list(ab, ba), counts = rep(.Machine$integer.max, 2L), delta = .3)
  row <- heavy$pairwise_summary[1L, ]
  expect_lt(abs(row$prob_greater - .5), 1e-12)
  expect_lt(abs(row$prob_similar - 1), 1e-12)
  expect_equal(row$prob_different, 0)
  expect_lt(abs(row$sd - 2.70454994e-5), 1e-12)
  tail <- ranking_bayes(list(ab, ba), counts = c(1000, 1000), delta = .3)
  expect_gt(tail$pairwise_summary$prob_different, 0)
  expect_lt(tail$pairwise_summary$prob_different, 1e-12)
  expect_error(ranking_bayes(list(ab), dprime_prior = prior_normal(0, 1e40)), "resolved")

  margin <- sensBayes:::.ranking_m2(12, 8, 2.5, NULL)
  f <- function(x) dnorm(x, 0, 2.5)*pnorm(x/sqrt(2))^12*pnorm(-x/sqrt(2))^8
  mass <- integrate(f, -Inf, Inf, rel.tol = 1e-12)$value
  q <- function(p) uniroot(function(x) integrate(f,-Inf,x,abs.tol=1e-14)$value/mass-p,
                          c(-6,6), tol=1e-13)$root
  low <- uniroot(function(x) f(q(x))-f(q(x+.95)), c(1e-7,.05-1e-7), tol=1e-13)$root
  tab <- sensBayes:::.ranking_interval(margin, .95)
  expect_lt(max(abs(tab[c("median","hdi_low","hdi_high")] - c(q(.5),q(low),q(low+.95)))), 1e-8)
})


test_that("the R core likelihood normalizes blocks with more than three items", {
  path <- c("a","b","c","d")
  data <- sensBayes:::.ranking_prepare(list(path), 7, NULL, NULL, path, NULL, "equal", "low_to_high")
  values <- rbind(c(0,.4,.3,.8), c(1,.2,.7,-.2))
  actual <- sensBayes:::.ranking_core_ll(values, data)
  expected <- apply(values, 1L, function(mu) 7 * ranking_probs(mu)$log_probs[1L])
  expect_lt(max(abs(actual - expected)), 1e-13)
})

check_wide_prior_moments <- function(fit, reference) {
  cols <- c("mean", "sd", "median", "hdi_low", "hdi_high")
  for (name in c("product_summary", "pairwise_summary")) {
    actual <- as.matrix(fit[[name]][cols])
    expected <- as.matrix(reference[[name]][cols])
    expect_lte(max(abs(actual - expected) / pmax(1, reference[[name]]$sd)), 1e-6)
  }
}

test_that("wide one-sided HDIs match refined and CDF oracles", {
  skip_on_cran()
  for (scale in c(20, 60, 200)) for (n in c(150, 499, 501)) {
    density <- function(y) exp(-y^2 / 2 + n * pnorm(y * scale / sqrt(2), log.p = TRUE))
    mass <- function(a, b) integrate(density, a, b, rel.tol = 1e-12, abs.tol = 1e-13)$value
    normalizer <- mass(-12, 0) + mass(0, 12)
    quantile <- function(p) uniroot(function(y) mass(-1, y) / normalizer - p,
                                    c(0, 10), tol = 1e-14)$root
    low <- uniroot(function(p) density(quantile(p)) - density(quantile(p + .95)),
                   c(1e-10, .05 - 1e-10), tol = 1e-14)$root
    interval <- c("median", "hdi_low", "hdi_high")
    oracle <- scale * c(quantile(.5), quantile(low), quantile(low + .95))
    positive <- NULL
    for (sign in c(1, -1)) {
      a <- if (sign > 0) n else 0
      b <- n - a
      fit <- sensBayes:::.ranking_m2(a, b, scale, NULL)
      fine <- sensBayes:::.ranking_m2(a, b, scale, NULL, refinement = 8L)
      observed <- sensBayes:::.ranking_interval(fit, .95)
      refined <- sensBayes:::.ranking_interval(fine, .95)
      expect_lte(max(abs(observed - refined)), 1e-6)
      target <- if (sign > 0) oracle else -oracle[c(1L, 3L, 2L)]
      expect_lte(max(abs(observed[interval] - target)), 1e-6)
      if (sign > 0) positive <- observed
    }
    expect_warning(
      data <- sensBayes:::.ranking_prepare(list(c("a", "b")), n, NULL, NULL, letters[1:3],
                                           "a", "equal", "low_to_high"), "Disconnected"
    )
    fit <- sensBayes:::.ranking_quadrature(data, scale, NULL, .95)
    fine <- sensBayes:::.ranking_quadrature(data, scale, NULL, .95, refinement = 4L)
    cols <- names(positive)
    expect_lte(max(abs(unlist(fit$product_summary[2L, cols]) - positive)), 1e-6)
    expect_lte(max(abs(unlist(fit$product_summary[2L, cols] - fine$product_summary[2L, cols]))), 1e-6)
    check_wide_prior_moments(fit, fine)
  }
})

test_that("extreme three-product fits converge on the centered scale", {
  skip_on_cran()
  original <- sensBayes:::.ranking_cones
  integrals <- numeric()
  testthat::local_mocked_bindings(
    .ranking_cones = function(...) {
      result <- original(...)
      integrals <<- c(integrals, result$evidence)
      result
    },
    .package = "sensBayes"
  )
  cases <- list(
    list(c("abc", "bac"), c(2147483647, 715827882), 1000),
    list(c("ab", "ba"), c(1, 1), 1e8),
    list(c("ab", "ba", "bc"), c(10, 5, 2), 1e8)
  )
  for (case in cases) {
    rows <- strsplit(case[[1L]], "")
    disconnected <- length(rows) == 2L && length(rows[[1L]]) == 2L
    prepare <- function() sensBayes:::.ranking_prepare(rows, case[[2L]], NULL, NULL, letters[1:3],
                                                        "a", "equal", "low_to_high")
    if (disconnected) expect_warning(data <- prepare(), "Disconnected") else data <- prepare()
    scale <- case[[3L]]
    fit <- sensBayes:::.ranking_quadrature(data, scale, NULL, .95)
    fine <- sensBayes:::.ranking_quadrature(data, scale, NULL, .95, refinement = 2L)
    check_wide_prior_moments(fit, fine)
    expect_lte(abs(diff(tail(integrals, 2L))), 1e-6)
    if (scale == 1e8) expect_lte(abs(fit$log_marginal_likelihood - fine$log_marginal_likelihood), 1e-6)
    if (disconnected) {
      expect_lte(abs(fit$product_summary$sd[2L] - sqrt(5 / 3)), 1e-6)
      expect_lte(abs(fit$log_marginal_likelihood + log(pi * scale)), 1e-6)
      expect_true(all(abs(fit$product_summary$mean) <= 1e-6 * fit$product_summary$sd))
    }
  }
})


test_that("MLE Held-Karp gradient and analytic observed Hessian match differences", {
  gradient <- sensBayes:::.ranking_dp_logz_and_grad
  for (t in c(2L, 3L, 4L, 8L, 12L)) {
    mu <- seq(-0.3, 0.5, length.out = t)^3
    delta <- seq_len(t - 1L) / sum(seq_len(t - 1L))
    fit <- gradient(mu, delta)
    expect_equal(fit$log_z, ranking_log_z(mu, delta), tolerance = 1e-12)
    for (j in seq_len(t)) {
      e <- diag(t)[, j] * 1e-5
      fd <- (ranking_log_z(mu + e, delta) - ranking_log_z(mu - e, delta)) / 2e-5
      expect_lt(abs(fit$mu[j] - fd), 1e-8)
    }
    if (t > 2L) {
      for (j in 2:(t - 1L)) {
        e <- (diag(t - 1L)[, j] - diag(t - 1L)[, 1L]) * 1e-6
        fd <- (ranking_log_z(mu, delta + e) - ranking_log_z(mu, delta - e)) / 2e-6
        expect_lt(abs(fit$delta[j] - fit$delta[1L] - fd), 1e-8)
      }
    }
  }
  a <- c(-100.001, -100, -99.999, -8.001, -8, -7.999, 8, 39)
  mills <- sensBayes:::.ranking_mills(a)
  expect_true(all(mills$h[1:7] > 0))
  expect_identical(c(mills$m[8L], mills$h[8L]), c(0, 0))
  expect_lt(abs(mills$m[2L] / 100.0099980009993 - 1), 2e-15)
  expect_lt(abs(mills$m[5L] / 8.121368112236113 - 1), 2e-14)

  paths <- lapply(c("ABC", "ACB", "BAC", "BCA", "CAB", "CBA"), strsplit, split = "")
  data <- sensBayes:::.ranking_prepare(lapply(paths, "[[", 1L), c(12, 5, 3, 2, 3, 1),
                                       NULL, NULL, NULL, NULL, "free", "low_to_high")
  obj <- sensBayes:::.ranking_mle_objective(data, sensBayes:::.ranking_mle_blocks(data), TRUE)
  at <- c(.3, .7, -.25)
  fit <- obj$evaluate(at, TRUE)
  for (j in seq_along(at)) {
    e <- diag(length(at))[, j] * 1e-5
    hi <- obj$evaluate(at + e)
    lo <- obj$evaluate(at - e)
    expect_lt(abs(fit$gradient[j] - (hi$loss - lo$loss) / 2e-5), 1e-8)
    expect_lt(max(abs(fit$h[, j] - (hi$gradient - lo$gradient) / 2e-5)), 1e-8)
  }
})

test_that("ranking MLE has exact signed pair inference and weighted safeguards", {
  paths <- strsplit(c("AB", "BA"), "")
  fit <- ranking_mle(paths, counts = c(12, 8), delta = .5, conf_level = .8)
  x <- qnorm(.6)
  exact <- sqrt(2)*x
  m <- dnorm(x)/c(.6, .4)
  se <- 1/sqrt(sum(c(12, 8)*m*(c(x, -x)+m))/2)
  expect_true(fit$converged)
  expect_lt(abs(fit$product_summary$estimate[2L] - exact), 1e-12)
  expect_lt(abs(fit$pairwise_summary$se - se), 1e-10)
  expect_lt(abs(fit$lrt_stat - 2*(12 * log(1.2) + 8 * log(.8))), 1e-12)
  expect_equal(fit$pairwise_summary$p_similar, pnorm((exact-.5)/se))
  expect_identical(summary(fit), fit$product_summary)
  expect_output(print(fit), "estimate")
  high <- ranking_mle(lapply(paths, rev), counts = c(12, 8), products = c("A", "B"),
                      order = "high_to_low", reference = "mean")
  expect_lt(max(abs(high$product_summary$estimate - c(-exact/2, exact/2))), 1e-12)
  literal <- ranking_mle(list(c("mean", "B"), c("B", "mean")), counts = c(12, 8))
  expect_identical(literal$reference, "mean")
  expect_equal(literal$product_summary$estimate[1L], 0)
  soft <- list(items = paths[[1L]], permutations = paths, probs = c(.6, .4), weight = 20)
  expect_warning(weighted <- ranking_mle(soft_pmfs = list(soft), delta = .5), "model-based")
  expect_true(all(is.na(c(weighted$lrt_stat, weighted$aic, weighted$wald_p))))
  expect_true(all(is.na(weighted$pairwise_summary[, c("z_stat", "p_value", "p_similar")])))
  expect_lt(abs(weighted$product_summary$estimate[2L] - exact), 1e-12)
  expect_warning(tiny <- ranking_mle(paths, weights = c(1e-12, 1e-12)), "model-based")
  expect_true(tiny$converged)
  expect_lt(abs(tiny$product_summary$estimate[2L]), 1e-12)
})

test_that("ranking MLE handles weak contrasts and large counts in either product order", {
  paths <- strsplit(c("AB", "BA", "BC", "CB"), "")
  for (products in strsplit(c("ABC", "CBA"), "")) {
    fit <- ranking_mle(paths, products = products, counts = c(1e9, 1e9, 3, 1))
    expect_true(fit$converged)
    tab <- fit$pairwise_summary
    row <- tab[tab$product_a %in% c("B", "C") & tab$product_b %in% c("B", "C"), ]
    expect_lt(abs(abs(row$estimate) - .95387255), 1e-7)
    expect_lt(abs(row$se / .96352672 - 1), 1e-6)
  }
  chain <- lapply(1:19, function(i) c(i, i+1L))
  fit <- ranking_mle(c(chain, lapply(chain, rev)), counts = rep(c(99, 1), each = 19),
                     reference = "mean")
  expect_true(fit$converged)
  expect_lt(abs(max(abs(fit$product_summary$estimate)) - 9.5 * sqrt(2) * qnorm(.99)), 1e-8)
  cyclic <- ranking_mle(strsplit(c("ABC", "BCA", "CAB"), ""), counts = rep(.Machine$integer.max, 3L))
  expect_true(cyclic$converged)
  expect_lt(abs(cyclic$lrt_stat), 1e-8)
})

test_that("ranking MLE reports uncertified fits without estimates", {
  cases <- list(
    list(c("AB", "CD"), c(1, 1), "equal", "disconnected"),
    list("ABC", 5, "equal", "separated"),
    list(c("ABCD", "BADC"), c(1, 1), "equal", "separated"),
    list(c("ACB", "BAC", "BCA"), c(2, 11, 17), "free", "boundary_threshold"),
    list(c("ABC", "CBA"), c(5, 5), "equal", "non_pd_hessian"),
    list(c("ABC", "CBA"), c(5, 5), "free", "boundary_threshold")
  )
  for (case in cases) {
    fit <- ranking_mle(strsplit(case[[1L]], ""), counts = case[[2L]], dependency = case[[3L]])
    expect_identical(fit$status, case[[4L]])
    expect_false(fit$converged)
    expect_true(is.na(fit$log_likelihood) && is.na(fit$lrt_p) && is.na(fit$dependency_lrt_p))
    expect_true(all(is.na(fit$product_summary$estimate)) && !nrow(fit$predicted_probs))
  }
  scc <- ranking_mle(strsplit(c("ABCD", "BADC"), ""))
  prefix <- "The frequentist MLE does not exist for these data because the rankings are separated: "
  expect_identical(scc$status_message, paste0(prefix,
    "no product in {C, D} was ever ranked below a product outside that group; ",
    "no product in {A, B} was ever ranked above a product outside that group."))
  solo <- ranking_mle(strsplit("ABC", ""))
  expect_identical(solo$status_message, paste0(prefix,
    "C was never ranked below another product; A was never ranked above another product."))
})

test_that("ranking MLE recovers both published fits and exports live parity", {
  fits <- list()
  oracles <- c(-3061.872970913505, -3060.327601849644, -558.018495928039, -555.914686854243)
  for (factory in list(ennis2013_table3, mckeon_gifts)) {
    dat <- factory()
    dat$source <- NULL
    for (dep in c("equal", "free")) {
      fit <- do.call(ranking_mle, c(dat, list(dependency = dep)))
      expect_true(fit$converged)
      expect_lt(abs(fit$log_likelihood - oracles[length(fits) + 1L]), 1e-8)
      expect_equal(sum(fit$predicted_probs$probability), 1)
      if (dep == "free") {
        is_table <- identical(factory, ennis2013_table3)
        mu <- if (is_table) c(0, .19535877, .49756263, .74879177) else c(0, .30876973, .24727195, -.09040917)
        r <- if (is_table) c(0, .39881861, .70023945, 1) else c(0, .16040135, .33873337, 1)
        expect_lt(max(abs(fit$product_summary$estimate - mu)), 1e-7)
        expect_lt(max(abs(fit$r_summary$estimate[1:4] - r)), 1e-7)
        expect_true(is.na(fit$wald_p) && is.na(fit$lrt_p))
        expect_identical(fit$dependency_lrt_df, 2L)
      }
      fits[[length(fits) + 1L]] <- unclass(fit)
    }
  }
  equal <- ranking_mle(strsplit(c("ABC", "ACB", "BAC", "BCA", "CAB", "CBA"), ""),
                       dependency = "free")
  expect_identical(equal$status, "unidentified_thresholds")
  expect_false(equal$converged)
  expect_true(is.na(equal$dependency_lrt_p))
  path <- Sys.getenv("SENSBAYES_RANKING_MLE_PARITY")
  if (nzchar(path)) jsonlite::write_json(fits, path, auto_unbox = TRUE, digits = NA,
                                        null = "null", na = "null")
})


test_that("ranking MLE preserves near-null likelihood ratio precision", {
  big <- .Machine$integer.max
  paths <- sensBayes:::.ranking_permutations(4L)
  balanced <- ranking_mle(matrix(LETTERS[paths], nrow(paths)), counts = rep(big, nrow(paths)))
  cyclic <- ranking_mle(strsplit(c("ABC","BCA","CAB"), ""), counts = rep(big, 3L))
  expect_true(balanced$converged && cyclic$converged)
  expect_lt(abs(balanced$lrt_stat), 1e-10)
  expect_lt(abs(cyclic$lrt_stat), 1e-10)
  near <- ranking_mle(strsplit(c("AB","BA"), ""), counts = c(big, big-100L))
  expect_true(near$converged)
  expect_lt(abs(near$lrt_stat - 2.328306491833009e-6), 1e-10)
})

test_that("ranking MLE checks the boundary and the restricted-model curvature", {
  cases <- list(
    list(c("ADB","EDB","BDC","BCA","BDA","CDE","BEC"), c(22,1,29,2,51,5,3)),
    list(c("BDC","DCB","ACD","ACB","BCD","CDA","CAB"), c(163,222,3,546,1991,19,614))
  )
  for (case in cases) {
    fit <- ranking_mle(strsplit(case[[1L]], ""), counts = case[[2L]], dependency = "free")
    expect_identical(fit$status, "boundary_threshold")
    expect_false(fit$converged)
  }
  rows <- strsplit(c("ABC","ACB","BAC","BCA","CAB","CBA"), "")
  counts <- c(5,22,13,28,24,18)
  equal <- ranking_mle(rows, counts = counts)
  free <- ranking_mle(rows, counts = counts, dependency = "free")
  expect_true(equal$converged && free$converged)
  expect_gt(diff(range(equal$product_summary$estimate)), .3)
  expect_true(is.na(free$dependency_lrt_p))
})

test_that("ranking MLE Mills and Newton calculations handle extremes", {
  a <- c(-1000,-100,-8.001,-8,-7.999,8,39,1e160,Inf)
  got <- sensBayes:::.ranking_mills(a)
  m <- c(1000.000999998,100.00999800099926,8.1223537889984225,
         8.1213681122361123,8.1203824387656773,5.052271083536886e-15)
  h <- c(.99999900000600006,.99990005995005171,.98567840788065975,
         .98567511655665918,.9856718241273662,4.041816866829511e-14)
  expect_lt(max(abs(got$m[1:6] / m - 1)), 2e-14)
  expect_lt(max(abs(got$h[1:6] / h - 1)), 1e-12)
  expect_identical(c(got$m[7:9], got$h[7:9]), rep(0, 6L))
  expect_null(sensBayes:::.ranking_mle_step(diag(c(1, 1e-14)), c(1, 1)))
  expect_null(sensBayes:::.ranking_mle_step(diag(2), c(Inf, 0)))
  rows <- strsplit(c("AB","BA"), "")
  rec <- list(items = rows[[1L]], permutations = rows, probs = c(.5,.5), weight = 2^-1074)
  stopifnot(rec$weight > 0)
  expect_error(ranking_mle(soft_pmfs = list(rec)), "Positive soft PMF mass underflows")
})


test_that("equal MLE restarts recover the higher likelihood of irregular rankings", {
  cases <- list(
    list(list(c(0, 1, 3, 2, 4), c(4, 2, 3, 1, 0), c(2, 4, 0, 3)), c(12, 11, 3),
         -104.049721970282, c(0, 4)),
    list(list(c(3, 4, 1, 2, 0), c(0, 2, 1, 4, 3), c(0, 3, 4, 2, 1)), c(40, 40, 39),
         -501.303870745732, c(3, 0))
  )
  for (case in cases) {
    fit <- ranking_mle(case[[1L]], counts = case[[2L]], products = 0:4, reference = "mean")
    expect_identical(fit$status, "ok")
    expect_true(fit$converged)
    expect_lt(abs(fit$log_likelihood - case[[3L]]), 1e-8)
    tab <- fit$product_summary
    expect_equal(as.numeric(tab$product[c(which.max(tab$estimate), which.min(tab$estimate))]),
                 case[[4L]])
  }
  fit <- ranking_mle(list(c("A", "B", "C"), c("C", "B", "A")), counts = c(5L, 5L))
  expect_false(identical(fit$status, "ok"))
  expect_false(fit$converged)
})

test_that("ranking probabilities exclude absolute contrasts at delta from difference", {
  data <- .ranking_prepare(list(c("a", "b")), 1L, NULL, NULL, NULL, NULL,
                           "equal", "low_to_high")
  samples <- c(-2, -1, 1, 2)
  values <- cbind(samples / 2, -samples / 2)
  weights <- rep(0.25, 4L)
  ranks <- t(apply(values, 1L, function(draw) rank(-draw)))
  marginal <- function(contrast) {
    axis <- drop(values %*% contrast)
    grid <- seq(min(axis), max(axis), length.out = 20L)
    list(nodes = axis, weights = weights, x = grid,
         pdf = rep(1 / diff(range(grid)), 20L), cdf = seq(0, 1, length.out = 20L))
  }
  for (path in list(NULL, marginal)) {
    fit <- .ranking_report(data, values, weights, ranks, delta = 1, prob = 0.95,
                           engine = "test", marginal = path)
    expect_equal(fit$pairwise_summary$prob_different, 0.5)
    expect_equal(fit$pairwise_summary$prob_similar, 0.5)
  }
})
