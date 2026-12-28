# Calculations and code generation shared by the Shiny app and its snippets.
`%||%` <- function(value, fallback) if (is.null(value)) fallback else value

dashboard_protocols <- c(Triangle = "triangle", Tetrad = "tetrad", "2-AFC" = "twoafc",
                         "3-AFC" = "threeafc", "Duo-trio" = "duotrio", Hexad = "hexad")
dashboard_prior_families <- c("HalfNormal", "Normal", "TruncatedNormal", "Uniform")
dashboard_groups <- c("session_id", "batch_id", "product_pair")

dashboard_datasets <- function() {
  frame <- function(correct, total) {
    data.frame(correct = as.integer(correct), total = as.integer(total),
               panelist_id = sprintf("P%02d", seq_along(correct)))
  }
  counts <- c(3, 8, 4, 9, 4, 7, 5, 8, 4, 9, 3, 7, 4, 8, 4, 9)
  first <- frame(counts, 10)
  second <- frame(counts + (seq_along(counts) - 1L) %% 3L - 1L, 10)
  first$session_id <- "S1"
  second$session_id <- "S2"
  list(
    moderate_difference = list(method = "triangle",
      data = frame(c(7, 8, 6, 8, 7, 9, 6, 8, 9, 5, 7, 8, 7, 6, 9), 12)),
    chance_level = list(method = "twoafc",
      data = frame(c(5, 4, 6, 5, 3, 7, 4, 6, 5, 5, 6, 4), 10)),
    high_heterogeneity = list(method = "tetrad", data = rbind(first, second))
  )
}

dashboard_prior <- function(family, loc = 0, scale = 1.5, lower = 0, upper = Inf) {
  switch(family,
    HalfNormal = sensBayes::prior_half_normal(scale),
    Normal = sensBayes::prior_normal(loc, scale),
    TruncatedNormal = sensBayes::prior_truncated_normal(loc, scale, lower, upper),
    Uniform = sensBayes::prior_uniform(lower, upper),
    stop("Unknown prior family.")
  )
}

dashboard_presets <- function() {
  list(
    "HalfNormal(0.75)" = sensBayes::prior_half_normal(0.75),
    "HalfNormal(1.5)" = sensBayes::prior_half_normal(1.5),
    "HalfNormal(2.4)" = sensBayes::prior_half_normal(2.4),
    "Uniform(0, 8)" = sensBayes::prior_uniform(0, 8),
    "TruncatedNormal(1.5, 0.75)" = sensBayes::prior_truncated_normal(1.5, 0.75, 0)
  )
}

dashboard_compare_presets <- function() {
  list("Small panel" = c(12, 30), "Clear difference" = c(24, 30),
       "Large panel" = c(375, 1000), "All correct" = c(10, 10),
       "Below chance" = c(2, 20))
}

dashboard_psi_inv <- function(p, method) {
  if (p <= sensBayes::psi(0, method)) return(0)
  if (p == 1) return(Inf)
  f <- function(d) sensBayes::psi(d, method) - p
  if (p <= sensBayes::psi(8, method)) {
    return(stats::uniroot(f, c(0, 8), tol = 1e-12)$root)
  }
  target <- log1p(-p)
  f <- function(d) sensBayes::log1m_psi(d, method) - target
  hi <- 16
  while (f(hi) > 0) hi <- 2 * hi
  stats::uniroot(f, c(8, hi), tol = 1e-12)$root
}

dashboard_frequentist_1d <- function(correct, total, method = "triangle",
                                      delta = 1, conf_level = 0.95) {
  scalar <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  whole <- function(x) scalar(x) && x == floor(x)
  if (!whole(total) || total < 1) stop("Enter a whole number of trials greater than zero.")
  if (!whole(correct) || correct < 0 || correct > total) {
    stop("Correct must be a whole number between zero and total trials.")
  }
  if (!scalar(delta) || delta <= 0) stop("Enter a positive, finite smallest d′ that matters.")
  if (!scalar(conf_level) || conf_level <= 0 || conf_level >= 1) {
    stop("Choose an interval level strictly between 0% and 100%.")
  }
  alpha <- (1 - conf_level) / 2
  low <- if (correct == 0) 0 else stats::qbeta(alpha, correct, total - correct + 1)
  high <- if (correct == total) 1 else {
    stats::qbeta(alpha, correct + 1, total - correct, lower.tail = FALSE)
  }
  list(d_prime = dashboard_psi_inv(correct / total, method),
       lower = dashboard_psi_inv(low, method), upper = dashboard_psi_inv(high, method),
       p_diff = stats::pbinom(correct - 1, total, sensBayes::psi(0, method), lower.tail = FALSE),
       p_sim = stats::pbinom(correct, total, sensBayes::psi(delta, method)))
}

# Split the shortest round-tripping decimal into digits and a decimal position.
# This avoids a binary rounding error when an input is exactly a decimal tie.
dashboard_decimal <- function(value, shift = 0L) {
  for (precision in seq_len(17L)) {
    label <- sprintf("%.*g", precision, abs(value))
    if (as.numeric(label) == abs(value)) break
  }
  parts <- strsplit(label, "e", fixed = TRUE)[[1L]]
  exponent <- if (length(parts) == 2L) as.integer(parts[2L]) else 0L
  point <- regexpr(".", parts[1L], fixed = TRUE)[1L]
  before <- if (point < 0) nchar(parts[1L]) else point - 1L
  digits <- gsub(".", "", parts[1L], fixed = TRUE)
  list(digits = digits, position = before + exponent + shift)
}

dashboard_fixed <- function(value, places = NULL, shift = 0L) {
  decimal <- dashboard_decimal(value, shift)
  digits <- decimal$digits
  point <- decimal$position
  if (point <= 0L) {
    digits <- paste0(strrep("0", 1L - point), digits)
    point <- 1L
  }
  if (is.null(places)) places <- max(0L, nchar(digits) - point)
  end <- point + places
  digits <- paste0(digits, strrep("0", max(0L, end + 1L - nchar(digits))))
  kept <- substr(digits, 1L, end)
  if (substr(digits, end + 1L, end + 1L) >= "5") {
    # Carry through trailing nines using decimal digits at any magnitude.
    carry <- sub("9*$", "", kept)
    if (!nzchar(carry)) {
      kept <- paste0("1", strrep("0", end))
      point <- point + 1L
    } else {
      last <- nchar(carry)
      kept <- paste0(substr(carry, 1L, last - 1L),
                     as.integer(substr(carry, last, last)) + 1L,
                     strrep("0", end - last))
    }
  }
  paste0(if (value < 0 && grepl("[1-9]", kept)) "-",
         sub("^0+(?=[0-9])", "", substr(kept, 1L, point), perl = TRUE),
         if (places > 0L) paste0(".", substring(kept, point + 1L)))
}

dashboard_fmt_pct <- function(p) {
  if (p >= 0.9995) return(">99.9%")
  if (p < 0.0005) return("<0.1%")
  paste0(dashboard_fixed(p, as.integer(p > 0.99 || p < 0.01), shift = 2L), "%")
}

dashboard_fmt_p <- function(p) {
  if (p < 0.001) return("p < 0.001")
  if (p >= 0.995) return("p ≈ 1")
  places <- function(x) 2L - floor(log10(x)) - 1L
  rounded <- as.numeric(dashboard_fixed(p, places(p)))
  paste0("p = ", dashboard_fixed(rounded, places(rounded)))
}

dashboard_fmt_d <- function(value) {
  if (is.infinite(value)) return("∞")
  if (abs(value) >= 1e9) return(sprintf("%.2e", value))
  dashboard_fixed(value, 2L)
}

dashboard_fmt_interval <- function(lower, upper) {
  paste(dashboard_fmt_d(lower), "to", dashboard_fmt_d(upper))
}

dashboard_fmt_level <- function(level) paste0(dashboard_fixed(level, shift = 2L), "%")

dashboard_prior_sensitivity_range <- function(correct, total, method, delta) {
  fits <- lapply(dashboard_presets()[1:3], function(prior) {
    sensBayes::discrim_bayes(correct, total, method = method, dprime_prior = prior)
  })
  probs <- vapply(fits, sensBayes::prob_different, numeric(1), delta = delta)
  range <- unique(vapply(range(probs), dashboard_fmt_pct, character(1)))
  label <- paste(range, collapse = " to ")
  if (correct == total) {
    means <- vapply(fits, function(fit) fit$mean, numeric(1))
    label <- paste0(label, " (d′ ", dashboard_fmt_interval(min(means), max(means)), ")")
  }
  label
}

dashboard_compare_takeaway <- function(correct, total, freq, probability, upper, level) {
  if (correct == total) return(paste(
    "Every answer was correct, so the standard estimate is infinite.",
    "The Bayesian one is finite, but the prior largely sets its size."
  ))
  if (freq$lower == 0 && freq$upper == 0) return(paste0(
    "Worse than guessing. The standard interval collapses to zero, which looks like certainty. ",
    "The Bayesian ", dashboard_fmt_level(level), " interval still reaches ",
    dashboard_fmt_d(upper), "."
  ))
  p <- dashboard_fmt_pct(probability)
  complement <- dashboard_fmt_pct(1 - probability)
  if (freq$p_diff < 0.05) {
    if (probability >= 0.95) return(
      "Both point to a difference, and it is very likely big enough to matter."
    )
    if (probability <= 0.05) return(
      paste0("Significant, but the chance it is too small to matter is ", complement, ".")
    )
    return(paste0("There is a difference. The chance it is big enough to matter is ", p, "."))
  }
  if (probability <= 0.05) return(paste0(
    "Not significant, and the chance any difference is too small to matter is ", complement, "."
  ))
  if (probability >= 0.95) return(
    "Not significant, but the prior and data together favour a difference. Check the prior."
  )
  paste0("Not significant does not mean the same. ",
         "The chance of a difference that matters is still ", p, ".")
}

dashboard_two_takeaway <- function(method, delta, probability) {
  lead <- if (method == "samediff") "The chance the difference is big enough to matter" else {
    paste("The chance d′ exceeds", dashboard_fmt_d(delta))
  }
  paste0(lead, " is ", dashboard_fmt_pct(probability), ".")
}

dashboard_prior_takeaway <- function(probabilities) {
  values <- unique(vapply(range(probabilities), dashboard_fmt_pct, character(1)))
  paste0("Across these priors, the chance of a difference that matters ",
         if (length(values) == 1L) paste("is", values) else {
           paste("runs from", values[1L], "to", values[2L])
         }, ".")
}

dashboard_protocol_takeaway <- function(protocol, d_prime) {
  paste0("At a true d′ of ", dashboard_fmt_d(d_prime), ", ", protocol,
         " gives the narrowest interval.")
}

dashboard_sample_size_takeaway <- function(n, probability, target, reached) {
  actual <- dashboard_fmt_pct(probability)
  goal <- dashboard_fmt_pct(target)
  if (reached) return(sprintf("Use %d trials. The chance of success is %s, meeting the %s target.",
                             n, actual, goal))
  if (probability < target && actual == goal) {
    actual <- paste0(dashboard_fixed(probability, 1L, shift = 2L), "%")
    goal <- paste0(dashboard_fixed(target, 1L, shift = 2L), "%")
    if (actual == goal) return(sprintf(
      "At %d trials, the chance of success is just below the %s target.",
      n, dashboard_fmt_pct(target)))
  }
  sprintf("At %d trials, the chance of success is %s, short of the %s target.", n, actual, goal)
}

dashboard_panel_takeaway <- function(fit) {
  limits <- sensBayes::hdi(fit, param = "dprime_pop")
  paste0("Estimated population median d′ is ", dashboard_fmt_d(fit$mean), " (",
         dashboard_fmt_level(fit$default_hdi_prob), " interval ",
         dashboard_fmt_interval(limits[1L], limits[2L]), ").")
}

dashboard_centered_log_prior <- function(x, prior, bounds) {
  if (prior$family == "mixture") return(sensBayes:::.prior_density_parts(x, prior, bounds)$log_density)
  if (prior$family == "uniform") return(rep(0, length(x)))
  anchor <- min(max(prior$loc, bounds[1]), bounds[2])
  shift <- (x - anchor) / prior$scale
  shift * ((prior$loc - anchor) / prior$scale - shift / 2)
}

dashboard_gl <- local({
  n <- 32L
  i <- seq_len(n - 1L)
  beta <- i / sqrt(4 * i^2 - 1)
  jacobi <- matrix(0, n, n)
  jacobi[cbind(i, i + 1L)] <- beta
  jacobi[cbind(i + 1L, i)] <- beta
  eig <- eigen(jacobi, symmetric = TRUE)
  list(x = eig$values, w = 2 * eig$vectors[1L, ]^2)
})

dashboard_gl_panels <- function(edges) {
  edges <- sort(unique(edges))
  a <- head(edges, -1L)
  b <- tail(edges, -1L)
  half <- (b - a) / 2
  list(x = as.vector(outer(dashboard_gl$x, half) +
                       rep(a + half, each = length(dashboard_gl$x))),
       w = as.vector(outer(dashboard_gl$w, half)))
}

dashboard_prior_edges <- function(prior, bounds) {
  sensBayes:::.prior_support_edges(prior, bounds)
}

dashboard_prior_density <- function(x, prior, bounds) {
  bounds <- c(max(bounds[1], prior$lower), min(bounds[2], prior$upper))
  if (bounds[1] >= bounds[2]) stop("The prior has empty support on these bounds.")
  edges <- dashboard_prior_edges(prior, bounds)
  if (!prior$family %in% c("uniform", "mixture")) {
    anchor <- min(max(prior$loc, bounds[1]), bounds[2])
    # Resolve a narrow peak at the boundary when the location is outside.
    width <- prior$scale / max(1, abs(prior$loc - anchor) / prior$scale)
    edges <- c(edges, pmin(bounds[2], pmax(bounds[1],
      anchor + c(-40, -8, -2, 2, 8, 40) * width)))
  }
  gl <- dashboard_gl_panels(edges)
  mass <- sum(exp(dashboard_centered_log_prior(gl$x, prior, bounds)) * gl$w)
  if (!is.finite(mass) || mass <= 0) stop("Prior density is unresolved on these bounds.")
  result <- numeric(length(x))
  inside <- x >= bounds[1] & x <= bounds[2]
  result[inside] <- exp(dashboard_centered_log_prior(x[inside], prior, bounds) - log(mass))
  result
}

dashboard_zoom <- function(bounds, mean, sd) {
  width <- 4 * max(sd, .Machine$double.eps * abs(mean))
  interval <- c(max(bounds[1], mean - width), min(bounds[2], mean + width))
  if (diff(interval) > 0) interval else bounds
}

dashboard_prior_axis <- function(bounds, prior, base_points = 401L) {
  if (prior$family == "uniform") return(numeric())
  anchor <- min(max(prior$loc, bounds[1]), bounds[2])
  width <- prior$scale / max(1, abs(prior$loc - anchor) / prior$scale)
  if (width == 0) return(anchor)
  radius <- (if (anchor != prior$loc) 40 else 8) * width
  base_step <- diff(bounds) / (base_points - 1L)
  # Bridge to the uniform grid without a wide trapezoid at the last tail node.
  bridge <- function(sign, end) {
    outer <- min(base_step, abs(end - anchor))
    if (outer <= radius) return(numeric())
    segments <- ceiling(log2(outer) - log2(radius))
    offsets <- 2^seq(log2(radius), log2(outer), length.out = segments + 1L)
    pmin(bounds[2], pmax(bounds[1], anchor + sign * offsets))
  }
  c(seq(max(bounds[1], anchor - radius), min(bounds[2], anchor + radius),
        length.out = 257L),
    bridge(-1, bounds[1]), bridge(1, bounds[2]))
}

dashboard_prior_overlay <- function(bounds, prior) {
  x <- sort(unique(c(seq(bounds[1], bounds[2], length.out = 401L),
                     dashboard_prior_axis(bounds, prior))))
  data.frame(x = x, density = dashboard_prior_density(x, prior, bounds))
}

dashboard_trapezoid <- function(axis) {
  intervals <- diff(axis) / 2
  c(intervals, 0) + c(0, intervals)
}

dashboard_log_diff <- function(z1, z2) {
  flip <- z1 > 0
  big <- stats::pnorm(ifelse(flip, -z1, z2), log.p = TRUE)
  small <- stats::pnorm(ifelse(flip, -z2, z1), log.p = TRUE)
  big + log(-expm1(pmin(small - big, 0)))
}

dashboard_2d_joint_surface <- function(fit, dprime_prior, tau_prior, zoom = TRUE,
                                       points = 180L) {
  db <- fit$integration_bounds$d_prime
  tb <- fit$integration_bounds$tau
  ts <- fit$tau_summary
  if (is.null(tb) || is.null(ts)) stop("A Tier 1 two-dimensional fit is required.")
  axis <- function(bounds, m, s, prior, extra = NULL) {
    focus <- dashboard_zoom(bounds, m, s)
    display <- if (zoom) focus else bounds
    extra <- extra[extra >= display[1] & extra <= display[2]]
    sort(unique(c(seq(display[1], display[2], length.out = points),
                  seq(focus[1], focus[2], length.out = points %/% 2L + 1L),
                  dashboard_prior_axis(display, prior, points), extra)))
  }
  d <- axis(db, fit$mean, fit$sd, dprime_prior, fit$d_grid)
  tau <- axis(tb, ts$mean, ts$sd, tau_prior)
  data <- fit$data
  lik <- function(d, tau) {
    if (fit$protocol == "anota") {
      h <- data$hits
      fa <- data$false_alarms
      counts <- c(h, data$n_a - h, fa, data$n_not_a - fa)
      logs <- list(stats::pnorm(d - tau, log.p = TRUE),
                   stats::pnorm(tau - d, log.p = TRUE),
                   stats::pnorm(-tau, log.p = TRUE),
                   stats::pnorm(tau, log.p = TRUE))
    } else {
      z1 <- (-tau - d) / sqrt(2)
      z2 <- (tau - d) / sqrt(2)
      mid <- dashboard_log_diff(z1, z2)
      if (fit$protocol == "twoac") {
        counts <- c(data$n_a, data$n_no_pref, data$n_b)
        logs <- list(stats::pnorm(z1, log.p = TRUE), mid,
                     stats::pnorm(-z2, log.p = TRUE))
      } else {
        counts <- c(data$ss, data$ds, data$sd, data$dd)
        a <- stats::pnorm(z1, log.p = TRUE)
        b <- stats::pnorm(-z2, log.p = TRUE)
        logs <- list(stats::pchisq(0.5 * tau^2, 1L, log.p = TRUE),
                     log(2) + stats::pnorm(-tau / sqrt(2), log.p = TRUE),
                     mid, pmax(a, b) + log1p(exp(-abs(a - b))))
      }
    }
    val <- numeric(length(d))
    for (i in which(counts > 0)) val <- val + counts[i] * logs[[i]]
    val
  }
  log_joint <- outer(d, tau, lik) +
    outer(dashboard_centered_log_prior(d, dprime_prior, db),
          dashboard_centered_log_prior(tau, tau_prior, tb), "+")
  peak <- max(log_joint)
  if (!is.finite(peak)) stop("The joint posterior has no finite mass in the plot bounds.")
  density <- exp(log_joint - peak)
  area <- sum(density * outer(dashboard_trapezoid(d), dashboard_trapezoid(tau)))
  if (!is.finite(area) || area <= 0) {
    stop("The joint posterior cannot be normalized on the plot bounds.")
  }
  list(d = d, tau = tau, density = density / area)
}

dashboard_efficiency <- function(methods, true_d, n, prior, hdi_prob) {
  fits <- lapply(methods, function(method) {
    k <- round(n * sensBayes::psi(true_d, method))
    sensBayes::discrim_bayes(k, n, method = method, dprime_prior = prior, hdi_prob = hdi_prob)
  })
  stats::setNames(fits, names(dashboard_protocols)[match(methods, dashboard_protocols)])
}

dashboard_compare_table <- function(fits, delta, hdi_prob) {
  if (!length(fits)) return(data.frame())
  do.call(rbind, lapply(names(fits), function(name) {
    fit <- fits[[name]]
    interval <- unname(sensBayes::hdi(fit, prob = hdi_prob))
    data.frame(Model = name, Mean = fit$mean, Median = fit$median, SD = fit$sd,
               "HDI lower" = interval[1], "HDI upper" = interval[2],
               "HDI Width" = diff(interval),
               "P(d′ > δ)" = sensBayes::prob_different(fit, delta),
               "P(d′ < δ)" = sensBayes::prob_similar(fit, delta), check.names = FALSE)
  }))
}

dashboard_transition_edges <- function(k, n, method, bounds) {
  lo <- bounds[1]
  hi <- bounds[2]
  psi_lo <- sensBayes::psi(lo, method)
  psi_hi <- sensBayes::psi(hi, method)
  unlist(lapply(k, function(kc) {
    pt <- min(max((kc - 0.5) / n, 1e-6), 1 - 1e-6)
    if (pt <= psi_lo) {
      dt <- lo
    } else if (pt >= psi_hi) {
      dt <- hi
    } else {
      a <- lo
      b <- hi
      for (i in seq_len(36L)) {
        mid <- (a + b) / 2
        if (sensBayes::psi(mid, method) < pt) a <- mid else b <- mid
      }
      dt <- (a + b) / 2
    }
    h <- min(1e-3, (hi - lo) / 4)
    dl <- max(lo, dt - h)
    dr <- min(hi, dt + h)
    slope <- diff(sensBayes::psi(c(dl, dr), method)) / max(dr - dl, 1e-9)
    sd <- max(sqrt(pt * (1 - pt) / n) / max(slope, 1e-3), 1e-4 * (hi - lo))
    edges <- dt + c(-8, -2.5, 0, 2.5, 8) * sd
    edges[edges > lo & edges < hi]
  }), use.names = FALSE)
}

dashboard_design_bounds <- function(design_prior) {
  if (is.numeric(design_prior)) {
    if (length(design_prior) != 1L || !is.finite(design_prior) || design_prior < 0) {
      stop("Point design d′ must be nonnegative and finite.")
    }
    return(NULL)
  }
  if (!inherits(design_prior, "sensbayes_prior")) {
    stop("Design prior must be a prior or a finite nonnegative d′.")
  }
  bounds <- c(max(0, design_prior$lower), min(8, design_prior$upper))
  if (bounds[1] >= bounds[2]) stop("Design prior has empty support on [0, 8].")
  bounds
}

dashboard_weighted_design <- function(design_prior, bounds, edges) {
  gl <- dashboard_gl_panels(sensBayes:::.prior_merge_edges(edges))
  log_p <- dashboard_centered_log_prior(gl$x, design_prior, bounds)
  if (!any(is.finite(log_p)) || anyNA(log_p) || any(log_p == Inf)) {
    stop("Design prior quadrature has no finite mass.")
  }
  weight <- gl$w * exp(log_p - max(log_p))
  mass <- sum(weight)
  if (!is.finite(mass) || mass <= 0) stop("Design prior quadrature has no finite mass.")
  list(x = gl$x, w = weight / mass)
}

dashboard_design_nodes <- function(design_prior, method, n, transitions, bounds) {
  if (is.null(bounds)) return(list(p = sensBayes::psi(design_prior, method), w = 1))
  edges <- c(dashboard_prior_edges(design_prior, bounds),
             dashboard_transition_edges(transitions, n, method, bounds))
  nodes <- dashboard_weighted_design(design_prior, bounds, edges)
  list(p = sensBayes::psi(nodes$x, method), w = nodes$w)
}

dashboard_cutoff <- function(n, qualifies, increasing, hint = NULL) {
  # Search for the first true count, reversing the index for similarity.
  predicate <- if (increasing) qualifies else function(k) qualifies(n - k)
  transform <- if (increasing) identity else function(k) n - k
  if (!is.null(hint)) {
    probe <- max(0L, min(n, transform(hint)))
    if (predicate(probe)) {
      if (probe == 0L || !predicate(probe - 1L)) return(transform(probe))
    } else if (probe < n && predicate(probe + 1L)) {
      return(transform(probe + 1L))
    }
  }
  lo <- 0L
  hi <- n + 1L
  while (lo < hi) {
    mid <- as.integer(floor((lo + hi) / 2))
    if (predicate(mid)) hi <- mid else lo <- mid + 1L
  }
  if (lo <= n) transform(lo) else NULL
}

dashboard_validate_assurance <- function(criterion, n_min, n_max, delta,
                                         prob_threshold, max_hdi_width, hdi_prob) {
  values <- list(n_min, n_max, delta, prob_threshold, max_hdi_width, hdi_prob)
  finite_scalar <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  counts <- list(n_min, n_max)
  positive_integer <- function(n) finite_scalar(n) && n >= 1 && n == floor(n)
  if (all(vapply(counts, positive_integer, logical(1))) && n_max < n_min) {
    stop(sprintf("Maximum n must be at least the minimum n (%s), which is set in Details.", n_min))
  }
  if (length(criterion) != 1L || !criterion %in% c("difference", "similarity", "hdi_width") ||
      !all(vapply(values, finite_scalar, logical(1))) ||
      n_min < 1 || n_max < 1 || n_max > 500L ||
      n_min != floor(n_min) || n_max != floor(n_max) ||
      delta <= 0 ||
      prob_threshold <= 0 || prob_threshold >= 1 || max_hdi_width <= 0 ||
      hdi_prob <= 0 || hdi_prob >= 1) {
    stop("Choose a valid criterion, sample-size range (1–500) and thresholds.")
  }
}

dashboard_assurance_at_n <- function(n, method, criterion, design_prior, analysis_prior,
                                     delta, prob_threshold, max_hdi_width, hdi_prob,
                                     hint = NULL) {
  dashboard_validate_assurance(criterion, n, n, delta, prob_threshold,
                               max_hdi_width, hdi_prob)
  bounds <- dashboard_design_bounds(design_prior)
  fit <- function(k) sensBayes::discrim_bayes(
    k, n, method = method, dprime_prior = analysis_prior, hdi_prob = hdi_prob)
  empty <- list(assurance = 0, critical_k_range = NULL, disconnected = FALSE, hint = NULL)
  disconnected <- FALSE
  cutoff <- NULL
  if (criterion == "hdi_width") {
    mask <- vapply(0:n, function(k) {
      diff(sensBayes::hdi(fit(k), prob = hdi_prob)) <= max_hdi_width
    }, logical(1))
    accepted <- which(mask) - 1L
    if (!length(accepted)) return(empty)
    disconnected <- any(diff(accepted) > 1L)
    critical <- if (!disconnected) range(accepted)
    transitions <- which(diff(as.integer(mask)) != 0L)
    condition <- function(p) vapply(p, function(q) {
      sum(stats::dbinom(accepted, size = n, prob = q))
    }, numeric(1))
  } else {
    increasing <- criterion == "difference"
    probability <- function(k) {
      if (analysis_prior$family == "mixture") {
        below <- sensBayes:::.grid_probability_below(fit(k), delta)
      } else {
        limits <- sensBayes:::.intersect_bounds(c(0, 8), analysis_prior, "analysis_prior", min_lower = 0)
        if (delta <= limits[1L]) return(as.numeric(increasing))
        if (delta >= limits[2L]) return(as.numeric(!increasing))
        grid <- sensBayes:::.solve_1d_grid(k, n, method, analysis_prior, limits[1L], limits[2L])
        below <- sensBayes:::.interp_cdf_hermite(delta, grid$grid, grid$pdf, grid$cdf)
      }
      if (increasing) 1 - below else below
    }
    cutoff <- dashboard_cutoff(n, function(k) probability(k) >= prob_threshold, increasing, hint)
    if (is.null(cutoff)) return(empty)
    if (increasing) {
      critical <- c(cutoff, n)
      transitions <- if (cutoff > 0) cutoff else integer()
      condition <- function(p) stats::pbinom(cutoff - 1L, n, p, lower.tail = FALSE)
    } else {
      critical <- c(0L, cutoff)
      transitions <- if (cutoff < n) cutoff + 1L else integer()
      condition <- function(p) stats::pbinom(cutoff, n, p)
    }
  }
  nodes <- dashboard_design_nodes(design_prior, method, n, transitions, bounds)
  list(assurance = min(1, max(0, sum(nodes$w * condition(nodes$p)))),
       critical_k_range = critical, disconnected = disconnected, hint = cutoff)
}

dashboard_assurance_scan <- function(method, criterion, design_prior, analysis_prior,
                                     n_min, n_max, target_assurance, delta,
                                     prob_threshold, max_hdi_width, hdi_prob,
                                     progress = NULL) {
  if (!is.numeric(target_assurance) || length(target_assurance) != 1L ||
      !is.finite(target_assurance) || target_assurance <= 0 || target_assurance >= 1) {
    stop("Choose an assurance target strictly between 0 and 1.")
  }
  dashboard_validate_assurance(criterion, n_min, n_max, delta,
                               prob_threshold, max_hdi_width, hdi_prob)
  dashboard_design_bounds(design_prior)
  method <- sensBayes::normalize_protocol(method)
  if (!method %in% dashboard_protocols) stop("Assurance requires a one-dimensional protocol.")
  if (!inherits(analysis_prior, "sensbayes_prior")) stop("Choose a valid analysis prior.")
  sizes <- seq.int(n_min, n_max)
  hint <- NULL
  results <- lapply(seq_along(sizes), function(i) {
    value <- dashboard_assurance_at_n(sizes[i], method, criterion, design_prior,
      analysis_prior, delta, prob_threshold, max_hdi_width, hdi_prob, hint = hint)
    hint <<- value$hint
    if (!is.null(progress)) progress(i / length(sizes))
    value
  })
  values <- vapply(results, function(x) x$assurance, numeric(1))
  qualified <- which(values >= target_assurance)
  best <- if (length(qualified)) qualified[1L] else which.max(values)
  list(table = data.frame(n = sizes, Assurance = values), sample_size = sizes[best],
       assurance = values[best], reached_target = length(qualified) > 0,
       critical_k_range = results[[best]]$critical_k_range,
       disconnected = results[[best]]$disconnected,
       critical_ranges = lapply(results, "[[", "critical_k_range"))
}

dashboard_assurance_curve <- dashboard_assurance_scan

dashboard_parse_hierarchical_csv <- function(text, groups = character()) {
  if (!is.character(text) || length(text) != 1L || is.na(text)) stop("Supply CSV text.")
  if (nchar(text, type = "bytes") > 1000000L) stop("CSV must be no larger than 1 MB.")
  if (!validUTF8(text)) stop("CSV must use UTF-8 encoding.")
  text <- sub("^\ufeff", "", text)
  if (grepl('"', text, fixed = TRUE)) {
    tokens <- dashboard_csv_tokens(text)
    delimiters <- tokens %in% c(",", "\r", "\n", "\r\n")
    adjacent_fields <- !utils::head(delimiters, -1L) & !utils::tail(delimiters, -1L)
    if (any(tokens == '"') || any(adjacent_fields)) {
      stop("CSV contains an unescaped or misplaced quote.", call. = FALSE)
    }
  }
  connection <- textConnection(text)
  on.exit(close(connection))
  fields <- utils::count.fields(connection, sep = ",", quote = '"', comment.char = "")
  if (!length(fields) || is.na(tail(fields, 1L))) stop("CSV has an invalid header or quote.")
  records <- fields[!is.na(fields)]
  if (length(records) < 3L) stop("CSV must have at least two rows.")
  if (length(records) > 2001L) stop("CSV must have at most 2000 rows.")
  if (any(records != records[1])) stop("Each CSV row must have one value per column.")
  data <- utils::read.csv(text = text, header = TRUE, colClasses = "character",
    na.strings = character(), check.names = FALSE, fill = FALSE)
  if (anyDuplicated(names(data))) stop("CSV column names must be unique.")
  if (!all(c("correct", "total") %in% names(data))) {
    stop("CSV must include correct and total columns.")
  }
  for (name in c("correct", "total")) {
    counts <- trimws(data[[name]])
    if (!all(grepl("^[0-9]+$", counts))) stop(name, " must contain nonnegative integers.")
    digits <- sub("^0+", "", counts)
    if (any(nchar(digits) > 10L)) stop("Counts cannot exceed 2147483647.")
    number <- as.numeric(ifelse(nzchar(digits), digits, "0"))
    if (any(number > .Machine$integer.max)) stop("Counts cannot exceed 2147483647.")
    data[[name]] <- as.integer(number)
  }
  if (any(data$total <= 0L | data$correct > data$total)) {
    stop("Counts must satisfy 0 <= correct <= total and total > 0.")
  }
  if (!all(groups %in% dashboard_groups & groups %in% names(data))) {
    stop("An enabled grouping column is missing.")
  }
  for (name in intersect(c("panelist_id", dashboard_groups), names(data))) {
    if (any(grepl("[\r\n]", data[[name]]))) stop(name, " cannot contain line breaks.")
  }
  for (name in c(intersect("panelist_id", names(data)), groups)) {
    labels <- data[[name]]
    if (any(!nzchar(trimws(labels))) || length(unique(labels)) < 2L) {
      stop(name, " needs nonblank IDs and at least two levels.")
    }
  }
  data
}

dashboard_sanitize_csv <- function(data) {
  sanitize <- function(x) {
    if (!is.character(x)) return(x)
    flagged <- !is.na(x) & grepl("^[[:space:]]*[=+@\t\r\n-]", x)
    x[flagged] <- paste0("'", x[flagged])
    x
  }
  names(data) <- sanitize(names(data))
  data[] <- lapply(data, sanitize)
  data
}

dashboard_csv_text <- function(data) {
  output <- character()
  con <- textConnection("output", "w", local = TRUE)
  tryCatch(utils::write.csv(data, con, row.names = FALSE), finally = close(con))
  paste(output, collapse = "\n")
}

dashboard_cmdstan_status <- function() {
  if (!requireNamespace("cmdstanr", quietly = TRUE)) {
    return(list(available = FALSE, message = "Install cmdstanr and CmdStan to sample."))
  }
  version <- tryCatch(cmdstanr::cmdstan_version(), error = function(e) NULL)
  if (is.null(version)) {
    return(list(available = FALSE, message = "Run cmdstanr::install_cmdstan() to sample."))
  }
  list(available = TRUE, message = paste("CmdStan", version))
}

dashboard_teal <- "#1f6270"
dashboard_slate <- "#6e7781"
dashboard_amber <- "#b45309"

dashboard_plot_theme <- function() {
  ggplot2::theme_minimal(base_size = 15) +
    ggplot2::theme(panel.grid.minor = ggplot2::element_blank(),
                   legend.position = "bottom",
                   plot.caption = ggplot2::element_text(size = 12))
}

dashboard_density_band <- function(d, pdf, delta) {
  if (!any(d >= delta)) return(data.frame(x = numeric(), density = numeric()))
  sensBayes:::.density_slice(d, pdf, max(delta, d[1L]), d[length(d)])
}

dashboard_plot_density <- function(d, pdf, xlim, name, delta = NULL,
                                    prior = NULL, interval = NULL) {
  keep <- d >= xlim[1L] & d <= xlim[2L]
  data <- data.frame(x = d[keep], density = pdf[keep])
  if (!is.null(prior)) prior <- prior[prior$x >= xlim[1L] & prior$x <= xlim[2L], ]
  band <- if (!is.null(interval)) dashboard_density_band(data$x, data$density, delta)
  peak <- max(0, data$density, prior$density)
  headroom <- if (!is.null(interval)) 1.4 else if (!is.null(delta)) 1.24 else 1.06
  ylim <- c(0, headroom * peak)
  show_delta <- !is.null(delta) && delta >= xlim[1L] && delta <= xlim[2L]
  arrow <- !is.null(interval) && any(is.infinite(interval))
  text_side <- if (show_delta && delta > mean(xlim)) 1 else 0
  lane <- ylim[2L] * 0.77
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    figure <- ggplot2::ggplot(data, ggplot2::aes(x = .data$x, y = .data$density))
    if (!is.null(band) && nrow(band) > 0L) {
      figure <- figure + ggplot2::geom_area(data = band, stat = "identity", position = "identity",
                                         fill = "#cce4e8")
    }
    figure <- figure + ggplot2::geom_line(colour = dashboard_teal, linewidth = 0.85)
    if (!is.null(prior)) {
      figure <- figure + ggplot2::geom_line(data = prior, colour = dashboard_slate,
                                           linetype = "dashed", linewidth = 0.7)
    }
    if (show_delta) {
      figure <- figure +
        ggplot2::geom_vline(xintercept = delta, colour = dashboard_amber, linetype = "dotted") +
        ggplot2::annotate("text", x = delta, y = ylim[2L] * 0.94, label = "matters",
                          colour = dashboard_amber, hjust = text_side, size = 4.3)
    }
    if (!is.null(interval)) {
      end <- if (arrow) xlim[2L] * 0.993 else interval["upper"]
      segment <- data.frame(start = interval["lower"], end = end, lane = lane)
      figure <- figure + ggplot2::geom_segment(
        data = segment, ggplot2::aes(x = .data$start, xend = .data$end,
                                    y = .data$lane, yend = .data$lane),
        inherit.aes = FALSE, colour = dashboard_slate, linewidth = 0.95,
        arrow = if (arrow) grid::arrow(length = grid::unit(0.12, "inches"), type = "closed")
      )
      if (is.finite(interval["estimate"])) {
        figure <- figure + ggplot2::annotate(
          "point", x = interval["estimate"], y = lane, colour = dashboard_slate, size = 2.5)
      }
    }
    figure <- figure +
      ggplot2::coord_cartesian(xlim = xlim, ylim = ylim, expand = FALSE,
                               clip = if (is.null(interval)) "on" else "off") +
      ggplot2::labs(x = "d′", y = name) + dashboard_plot_theme()
    if (!is.null(interval)) {
      figure <- figure + ggplot2::annotate(
        "text", x = xlim[1L] + 0.015 * diff(xlim), y = lane, label = "Frequentist interval",
        hjust = 0, vjust = -0.7, colour = dashboard_slate, size = 4.3)
    }
    if (!is.null(prior)) figure <- figure + ggplot2::labs(caption = "Prior (dashed)")
    print(figure)
    return(invisible(figure))
  }
  graphics::plot(data$x, data$density, type = "n", xlim = xlim, ylim = ylim, xaxs = "i",
                 xlab = "d′", ylab = name, cex = 1)
  if (!is.null(band) && nrow(band) > 0L) {
    graphics::polygon(c(band$x[1L], band$x, tail(band$x, 1L)),
                      c(0, band$density, 0), col = "#cce4e8", border = NA)
  }
  graphics::lines(data$x, data$density, col = dashboard_teal, lwd = 2)
  if (!is.null(prior)) {
    graphics::lines(prior$x, prior$density, col = dashboard_slate, lty = 2)
  }
  if (show_delta) {
    graphics::abline(v = delta, col = dashboard_amber, lty = 3)
    graphics::text(delta, ylim[2L] * 0.96, "matters", col = dashboard_amber,
                   pos = if (text_side == 1) 2 else 4)
  }
  if (!is.null(interval)) {
    end <- if (arrow) xlim[2L] * 0.993 else interval["upper"]
    if (arrow) graphics::arrows(interval["lower"], lane, end, lane, length = 0.12,
                                col = dashboard_slate, lwd = 2)
    else graphics::segments(interval["lower"], lane, end, lane, col = dashboard_slate, lwd = 2)
    if (is.finite(interval["estimate"])) {
      graphics::points(interval["estimate"], lane, pch = 19, col = dashboard_slate, xpd = TRUE)
    }
    graphics::text(xlim[1L] + 0.015 * diff(xlim), lane, "Frequentist interval",
                   adj = c(0, -0.7), col = dashboard_slate)
  }
  if (!is.null(prior)) {
    graphics::legend("right", "Prior (dashed)", col = dashboard_slate, lty = 2, bty = "n")
  }
  invisible(list(overlay = prior, ylim = ylim, xlim = xlim, arrow = arrow))
}

dashboard_plot_compare <- function(freq, fit, delta, hdi_prob, prior = NULL) {
  band <- sensBayes::hdi(fit, prob = hdi_prob)
  i <- which(fit$d_cdf >= 0.999)[1L]
  visible <- if (is.na(i)) tail(fit$d_grid, 1L) else fit$d_grid[i]
  interval <- c(estimate = freq$d_prime, lower = freq$lower, upper = freq$upper)
  xlim <- c(0, 1.1 * max(delta, interval[is.finite(interval)], visible, band))
  overlay <- if (!is.null(prior)) dashboard_prior_overlay(fit$integration_bounds$d_prime, prior)
  dashboard_plot_density(fit$d_grid, fit$d_pdf, xlim, "Bayesian density",
                         delta, overlay, interval)
}

dashboard_plot_posterior <- function(fit, delta, hdi_prob, prior = NULL) {
  bounds <- fit$integration_bounds$d_prime
  overlay <- if (!is.null(prior)) dashboard_prior_overlay(bounds, prior)
  limits <- sensBayes::hdi(fit, prob = hdi_prob)
  upper <- max(1.10 * limits[2L], fit$mean + 4 * fit$sd, min(delta, bounds[2L]))
  xlim <- if (is.null(prior)) c(bounds[1L], min(bounds[2L], upper)) else bounds
  dashboard_plot_density(fit$d_grid, fit$d_pdf, xlim, "Posterior density", delta, overlay)
}

dashboard_plot_panel_posterior <- function(fit) {
  draws <- fit$draws$dprime_pop
  if (!dashboard_has_density(draws)) return(invisible(NULL))
  density <- stats::density(draws, from = 0)
  dashboard_plot_density(density$x, density$y, range(density$x), "Population density")
}

dashboard_has_density <- function(draws) {
  if (length(draws) < 2L || any(!is.finite(draws))) return(FALSE)
  sd <- stats::sd(draws)
  is.finite(sd) && sd > 0
}

dashboard_hierarchical_summary <- function(fit) {
  for (key in c(fit$scalar_params, grep("^dprime_panelist\\[", names(fit$draws), value = TRUE))) {
    draws <- fit$draws[[key]]
    draws[!is.finite(draws)] <- NA_real_
    fit$draws[[key]] <- draws
  }
  summary(fit, include_panelists = TRUE)
}

dashboard_plot_contour <- function(surface) {
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    # ggplot2 indexes contour coordinates as factor levels, so adjacent
    # floating-point nodes can share the same rendered coordinate label.
    d <- !duplicated(as.character(surface$d))
    tau <- !duplicated(as.character(surface$tau))
    grid <- expand.grid(d = surface$d[d], tau = surface$tau[tau])
    grid$density <- as.vector(surface$density[d, tau, drop = FALSE])
    figure <- ggplot2::ggplot(grid, ggplot2::aes(
      x = .data$d, y = .data$tau, z = .data$density)) +
      ggplot2::geom_contour(colour = dashboard_teal,
                            breaks = seq(0, max(surface$density), length.out = 14L)[2:13]) +
      ggplot2::scale_x_continuous(expand = c(0, 0)) +
      ggplot2::scale_y_continuous(expand = c(0, 0)) +
      ggplot2::labs(x = "d′", y = "τ") + dashboard_plot_theme()
    print(figure)
    return(invisible(figure))
  }
  graphics::contour(surface$d, surface$tau, surface$density,
                    levels = seq(0, max(surface$density), length.out = 14L)[2:13],
                    xlab = "d′", ylab = "τ", xaxs = "i", yaxs = "i",
                    col = dashboard_teal, drawlabels = FALSE)
  invisible(surface)
}

dashboard_plot_series <- function(data, x_label, y_label, target = NULL, upper = NULL) {
  groups <- split(data, data$series)
  colours <- c(dashboard_teal, dashboard_slate, "#4c51bf", "#26734d", "#a73d56", "#4d626a")
  colours <- stats::setNames(colours[seq_along(groups)], names(groups))
  patterns <- stats::setNames(seq_along(groups), names(groups))
  xlim <- range(data$x)
  if (x_label == "d′" && min(data$x) >= 0) xlim[1L] <- 0
  if (!is.null(upper)) xlim[2L] <- min(xlim[2L], upper)
  ylim <- range(c(data$y[data$x <= xlim[2L]], target))
  multi <- length(groups) > 1L
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    figure <- ggplot2::ggplot(data, ggplot2::aes(x = .data$x, y = .data$y,
                                              color = .data$series))
    if (anyDuplicated(data$series)) {
      figure <- figure + ggplot2::geom_line(ggplot2::aes(linetype = .data$series), linewidth = .8)
    } else figure <- figure + ggplot2::geom_point()
    if (!is.null(target)) {
      figure <- figure + ggplot2::geom_hline(
        yintercept = target, linetype = "dotted", colour = dashboard_amber) +
        ggplot2::annotate("text", x = max(data$x), y = target, label = "target",
                          hjust = 1, vjust = -0.3, colour = dashboard_amber, size = 4.3) +
        ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = c(.05, .14)))
    }
    figure <- figure + ggplot2::labs(x = x_label, y = y_label, color = NULL, linetype = NULL) +
      dashboard_plot_theme() + ggplot2::scale_colour_manual(values = colours) +
      ggplot2::scale_linetype_manual(values = patterns) +
      ggplot2::guides(colour = ggplot2::guide_legend(ncol = 2),
                     linetype = ggplot2::guide_legend(ncol = 2)) +
      ggplot2::theme(legend.key.width = grid::unit(18, "pt"),
                     legend.text = ggplot2::element_text(size = 12))
    if (diff(xlim) > 0 && x_label == "d′") {
      figure <- figure + ggplot2::coord_cartesian(xlim = xlim) +
        ggplot2::scale_x_continuous(expand = c(0, 0))
    }
    if (!multi) figure <- figure + ggplot2::theme(legend.position = "none")
    print(figure)
    return(invisible(figure))
  }
  span <- max(diff(ylim), 0.05)
  if (!is.null(target)) ylim[2L] <- ylim[2L] + .14 * span
  if (multi) {
    key_width <- max(graphics::strwidth(names(groups), units = "inches")) +
      5 * graphics::par("cin")[1L]
    legend_columns <- if (2 * key_width <= graphics::par("pin")[1L]) 2L else 1L
    ylim[2L] <- ylim[2L] + (.16 + .1 * ceiling(length(groups) / legend_columns)) * span
  }
  graphics::plot(xlim, ylim, type = "n", xaxs = "i",
                 xlab = x_label, ylab = y_label, cex = 1)
  if (!is.null(target)) {
    graphics::abline(h = target, lty = 3, col = dashboard_amber)
    graphics::text(max(data$x), target, "target", adj = c(1, -0.35), col = dashboard_amber)
  }
  for (i in seq_along(groups)) {
    g <- groups[[i]]
    graphics::lines(g$x, g$y, type = if (nrow(g) > 1L) "l" else "p",
                    col = colours[i], lty = patterns[i], lwd = 2)
  }
  if (multi) graphics::legend("top", names(groups), col = colours, lty = patterns,
                              ncol = legend_columns, cex = 1.0, bty = "n", seg.len = 1.5, x.intersp = .5)
  invisible(data)
}

dashboard_plot_forest <- function(summary) {
  data <- summary[!is.na(summary$panelist_label) & is.finite(summary$mean) &
                    is.finite(summary$hdi_low) & is.finite(summary$hdi_high), , drop = FALSE]
  if (!nrow(data)) return(invisible(data))
  data <- data[order(data$mean), , drop = FALSE]
  label <- as.character(data$panelist_label)
  upper <- max(0, data$mean, data$hdi_low, data$hdi_high)
  xlim <- c(0, if (upper > 0) 1.08 * upper else 0.1)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    data$panelist <- factor(label, levels = label)
    figure <- ggplot2::ggplot(data, ggplot2::aes(x = .data$mean, y = .data$panelist)) +
      ggplot2::geom_errorbar(ggplot2::aes(xmin = .data$hdi_low, xmax = .data$hdi_high),
                            orientation = "y", width = 0.2, colour = dashboard_teal) +
      ggplot2::geom_point(colour = dashboard_teal) +
      ggplot2::scale_x_continuous(expand = c(0, 0)) +
      ggplot2::coord_cartesian(xlim = xlim, clip = "off") +
      ggplot2::labs(x = "Panelist d′", y = "Panelist") +
      dashboard_plot_theme()
    print(figure)
    return(invisible(figure))
  }
  y <- seq_len(nrow(data))
  graphics::plot(data$mean, y, xlim = xlim, xaxs = "i",
                 yaxt = "n", xlab = "Panelist d′", ylab = "Panelist")
  graphics::axis(2, at = y, labels = label, las = 1)
  graphics::segments(data$hdi_low, y, data$hdi_high, y, col = dashboard_teal)
  graphics::points(data$mean, y, pch = 19, col = dashboard_teal, xpd = TRUE)
  invisible(data)
}

dashboard_code_value <- function(value) {
  if (inherits(value, "sensbayes_prior")) {
    if (value$family == "mixture") {
      parts <- vapply(value$components, dashboard_code_value, character(1))
      return(sprintf("sensBayes::prior_mixture(list(%s), %s)",
                     paste(parts, collapse = ", "), dashboard_code_value(value$weights)))
    }
    args <- switch(value$family,
      half_normal = list(value$scale), normal = list(value$loc, value$scale),
      truncated_normal = list(value$loc, value$scale, value$lower, value$upper),
      uniform = list(value$lower, value$upper))
    return(paste0("sensBayes::prior_", value$family, "(",
                  paste(vapply(args, dashboard_code_value, character(1)), collapse = ", "), ")"))
  }
  paste(deparse(value, width.cutoff = 80L, control = c("keepNA", "keepInteger")), collapse = "\n")
}

dashboard_code_call <- function(name, options) {
  args <- paste0("  ", names(options), " = ",
                 vapply(options, dashboard_code_value, character(1)))
  paste0(name, "(\n", paste(args, collapse = ",\n"), "\n)")
}

dashboard_helpers_source <- paste0(
  'source(system.file("shiny", "helpers.R", package = "sensBayes", ',
  "mustWork = TRUE), local = TRUE)\n\n"
)

dashboard_compare_tab_table <- function(freq, fit, delta, level) {
  limits <- sensBayes::hdi(fit, prob = level)
  data.frame(Approach = c("Frequentist", "Bayesian"),
             estimate = c(freq$d_prime, fit$mean), lower = c(freq$lower, limits[1L]),
             upper = c(freq$upper, limits[2L]), p_difference = c(freq$p_diff, NA_real_),
             p_similarity = c(freq$p_sim, NA_real_),
             chance_above = c(NA_real_, sensBayes::prob_different(fit, delta)),
             chance_below = c(NA_real_, sensBayes::prob_similar(fit, delta)))
}

dashboard_compare_tab_code <- function(options, delta, level) {
  freq <- c(options[c("correct", "total", "method")], list(delta = delta, conf_level = level))
  sensitivity <- freq[c("correct", "total", "method", "delta")]
  paste0(dashboard_helpers_source, "frequentist <- ",
         dashboard_code_call("dashboard_frequentist_1d", freq), "\nbayesian <- ",
         dashboard_code_call("sensBayes::discrim_bayes", options), "\ncomparison <- ",
         dashboard_code_call("dashboard_compare_tab_table",
           list(freq = quote(frequentist), fit = quote(bayesian), delta = delta, level = level)),
         "\nother_priors <- ",
         dashboard_code_call("dashboard_prior_sensitivity_range", sensitivity),
         '\nprint(comparison)\ncat("Other priors:", other_priors, "\\n")')
}

dashboard_tier1_code <- function(options, delta = 0.5) {
  paste0("fit <- ", dashboard_code_call("sensBayes::discrim_bayes", options),
         "\ndelta <- ", dashboard_code_value(delta),
         '\nprobabilities <- c("P(d′ > δ)" = sensBayes::prob_different(fit, delta),',
         '\n                   "P(d′ < δ)" = sensBayes::prob_similar(fit, delta))',
         "\nprint(summary(fit))\nprint(probabilities)")
}

dashboard_compare_code <- function(mode, options, delta = 0.5) {
  hdi <- if (is.null(options$hdi_prob)) 0.95 else options$hdi_prob
  summaries <- paste0("\ndelta <- ", dashboard_code_value(delta),
    "\ncomparison <- dashboard_compare_table(fits, delta, ", dashboard_code_value(hdi), ")",
    "\nprint(comparison)")
  if (mode == "Protocol efficiency") {
    return(paste0(dashboard_helpers_source, "fits <- ",
                  dashboard_code_call("dashboard_efficiency", options),
                  summaries))
  }
  priors <- options$presets
  options$presets <- NULL
  values <- vapply(priors, dashboard_code_value, character(1))
  assignments <- paste(dashboard_code_value(names(priors)), collapse = "")
  paste0(dashboard_helpers_source, "priors <- stats::setNames(list(", paste(values, collapse = ", "), "), ",
         assignments, ")\n",
         "fits <- lapply(priors, function(prior) ",
         dashboard_code_call("sensBayes::discrim_bayes", c(options, list(dprime_prior = quote(prior)))),
         ")", summaries)
}

dashboard_assurance_code <- function(options) {
  paste0(dashboard_helpers_source, "curve <- ",
         dashboard_code_call("dashboard_assurance_curve", options), "\ncurve$table")
}

dashboard_hierarchical_code <- function(text, groups, options) {
  group_names <- c("panelist_id", groups)
  paste0(dashboard_helpers_source,
         "data <- ", dashboard_code_call("dashboard_parse_hierarchical_csv",
                                           list(text = text, groups = groups)), "\n",
         "groups <- intersect(", dashboard_code_value(group_names), ", names(data))\n",
         "options <- ", dashboard_code_call("list", options), "\n",
         "fit <- do.call(sensBayes::hierarchical_discrim, ",
         "c(as.list(data[c('correct', 'total', groups)]), options))\n",
         "summary(fit, include_panelists = TRUE)")
}

dashboard_history_presets <- list(
  "Consistent category" = data.frame(
    correct = c(11, 10, 20, 16, 18, 17, 14, 18, 17, 7, 5, 21, 12, 15, 20, 15, 10, 17, 10, 9, 15, 15, 13, 15, 14),
    total = c(29, 26, 27, 30, 26, 34, 26, 35, 32, 25, 26, 35, 30, 34, 31, 29, 26, 29, 26, 25, 33, 29, 32, 30, 35),
    protocol = "tetrad"
  ),
  "Prior conflict" = data.frame(
    correct = c(21, 22, 25, 21, 22, 26, 23, 21, 24, 25, 16, 21, 29, 19, 27, 20, 22, 25, 20, 24),
    total = c(27, 27, 29, 27, 31, 35, 31, 29, 27, 29, 25, 29, 33, 26, 32, 27, 29, 28, 31, 30),
    protocol = "tetrad"
  )
)
dashboard_history_sample <- paste0(
  "correct,total,protocol\n12,30,Triangle\n11,28,Triangle\n",
  "16,31,Tetrad\n13,29,Tetrad\n21,30,2-AFC\n18,28,2-AFC\n"
)
dashboard_history_cache <- function(fit, keep = 24L) {
  entries <- list()
  function(studies) {
    force(studies)
    for (entry in entries) if (identical(entry$key, studies)) return(entry$value)
    value <- fit(studies)
    entries <<- utils::head(c(list(list(key = studies, value = value)), entries), keep)
    value
  }
}

dashboard_history_safeguard <- function(fit, weight) {
  if (weight > 0) {
    fit$prior <- sensBayes::prior_mixture(
      list(fit$map_prior, fit$robust_component), c(1 - weight, weight)
    )
    fit$robust_weight <- weight
  }
  fit
}

dashboard_history_models <- c("No history", "History with safeguard", "History, no safeguard")

dashboard_parse_historical_csv <- function(text) {
  if (is.raw(text)) {
    if (length(text) > 1e6) stop("Past tests CSV must be no larger than 1 MB.")
    if (any(text == as.raw(0))) stop("Use one past test per line, with standard line breaks.")
    text <- rawToChar(text)
    Encoding(text) <- "UTF-8"
  }
  if (!is.character(text) || length(text) != 1L || is.na(text) || !validUTF8(text)) {
    stop("Save past tests as a UTF-8 CSV.")
  }
  text <- enc2utf8(text)
  if (nchar(text, type = "bytes") > 1e6) stop("Past tests CSV must be no larger than 1 MB.")
  text <- gsub("\r\n", "\n", text, fixed = TRUE)
  if (grepl("\r", text, fixed = TRUE)) stop("Use one past test per line, with standard line breaks.")
  lines <- strsplit(substring(text, if (startsWith(text, "\ufeff")) 2L else 1L), "\n", fixed = TRUE)[[1L]]
  header <- if (length(lines)) strsplit(lines[1L], ",", fixed = TRUE)[[1L]] else character()
  if (length(header) != 3L || !all(grepl('^([a-z]+|"[a-z]+")$', header)) ||
      !identical(gsub('"', "", header, fixed = TRUE), c("correct", "total", "protocol")) ||
      endsWith(lines[1L], ",")) {
    stop("Use exactly these CSV headers: correct,total,protocol.")
  }
  count <- length(lines) - 1L
  if (count < 1L) stop("Enter at least one past test.")
  if (count > 500L) stop("Enter at most 500 past tests.")
  number <- '(?:[ ]*[0-9]{1,10}[ ]*|"[ ]*[0-9]{1,10}[ ]*")'
  protocol <- '(?:[ ]*[A-Za-z0-9][A-Za-z0-9 _-]*|"[ ]*[A-Za-z0-9][A-Za-z0-9 _-]*")'
  pattern <- paste0("^(", number, "),(", number, "),(", protocol, ")$")
  rows <- lapply(seq_len(count), function(i) {
    line <- i + 1L
    fields <- regmatches(lines[line], regexec(pattern, lines[line], perl = TRUE))[[1L]]
    if (length(fields) != 4L) stop(sprintf("Line %d needs integer correct and total counts and one protocol.", line))
    values <- trimws(gsub('"', "", fields[-1L], fixed = TRUE))
    k <- as.numeric(values[1L])
    n <- as.numeric(values[2L])
    if (k > n || n < 1 || n > 2147483647) {
      stop(sprintf("Line %d needs 0 ≤ correct ≤ total ≤ 2147483647 and total ≥ 1.", line))
    }
    method <- tryCatch(sensBayes::normalize_protocol(values[3L]), error = function(e) NA_character_)
    if (is.na(method) || !method %in% dashboard_protocols) {
      stop(sprintf("Line %d needs a known one-dimensional protocol.", line))
    }
    data.frame(correct = k, total = n, protocol = method)
  })
  do.call(rbind, rows)
}

dashboard_stable_scan <- function(n, probabilities, target) {
  below <- which(probabilities < target)
  last <- length(n)
  stable <- probabilities[last] >= target
  dipped <- !stable && any(probabilities >= target)
  i <- if (stable) max(c(0L, below)) + 1L else if (dipped) last else which.max(probabilities)
  list(n = n[i], chance = probabilities[i], stable = stable, dipped = dipped)
}

dashboard_trials_label <- function(row, minimum, maximum, target, target_text = NULL) {
  if (row$stable) return(if (row$n == minimum && row$n > 1L) paste(row$n, "or fewer") else as.character(row$n))
  if (row$dipped) {
    if (is.null(target_text)) target_text <- dashboard_scan_target_text(target, row$chance)
    return(paste("Dips below", target_text, "at", maximum))
  }
  paste("Not reached by", maximum)
}

dashboard_window_design <- function(design, delta, criterion) {
  bounds <- dashboard_design_bounds(design)
  if (is.null(bounds)) {
    side <- if (criterion == "difference") design > delta else design < delta
    return(list(mean = design, side = as.numeric(side)))
  }
  edges <- c(dashboard_prior_edges(design, bounds),
             delta[delta > bounds[1L] & delta < bounds[2L]])
  node <- dashboard_weighted_design(design, bounds, edges)
  on_side <- if (criterion == "difference") node$x > delta else node$x < delta
  list(mean = sum(node$x * node$w), side = min(1, max(0, sum(node$w[on_side]))))
}

dashboard_rejection_probability <- function(criterion, n, k, p) {
  if (criterion == "difference") stats::pbinom(k - 1, n, p, lower.tail = FALSE) else stats::pbinom(k, n, p)
}

dashboard_frequentist_power_curve <- function(method, criterion, design_prior, n_min, n_max,
                                              delta, prob_threshold) {
  dashboard_validate_assurance(criterion, n_min, n_max, delta, prob_threshold, 1, 0.95)
  method <- sensBayes::normalize_protocol(method)
  if (!criterion %in% c("difference", "similarity") || !method %in% dashboard_protocols) {
    stop("Choose a one-sided goal and a one-dimensional protocol.")
  }
  design <- dashboard_window_design(design_prior, delta, criterion)$mean
  null <- sensBayes::psi(delta, method)
  alternative <- sensBayes::psi(design, method)
  eps <- .Machine$double.eps
  alpha <- min((1 - prob_threshold) * (1 + 4 * eps), 1 - eps / 2)
  sizes <- seq.int(n_min, n_max)
  increasing <- criterion == "difference"
  cutoff <- vapply(sizes, function(n) {
    k <- dashboard_cutoff(n, function(k) dashboard_rejection_probability(criterion, n, k, null) <= alpha,
                          increasing)
    if (!is.null(k)) k else if (increasing) n + 1L else -1L
  }, numeric(1))
  data.frame(
    n = sizes,
    Frequentist = dashboard_rejection_probability(criterion, sizes, cutoff, alternative),
    "Frequentist boundary" = dashboard_rejection_probability(criterion, sizes, cutoff, null),
    "Frequentist cutoff" = cutoff, check.names = FALSE
  )
}

dashboard_sample_size_comparison <- function(method, criterion, design_prior, analysis_prior,
                                             n_min, n_max, target_assurance, delta,
                                             prob_threshold, max_hdi_width, hdi_prob,
                                             progress = NULL) {
  curve <- dashboard_assurance_curve(method, criterion, design_prior, analysis_prior,
    n_min, n_max, target_assurance, delta, prob_threshold, max_hdi_width, hdi_prob, progress)
  table <- data.frame(n = curve$table$n, Bayesian = curve$table$Assurance)
  bayes <- dashboard_stable_scan(table$n, table$Bayesian, target_assurance)
  answer <- list(table = table, bayesian = bayes, frequentist = NULL,
                 sample_size = bayes$n, assurance = bayes$chance, reached_target = bayes$stable)
  if (criterion == "hdi_width") return(answer)
  null <- sensBayes::psi(delta, method)
  boundary <- vapply(seq_along(table$n), function(i) {
    limits <- curve$critical_ranges[[i]]
    if (is.null(limits)) return(0)
    cutoff <- limits[if (criterion == "difference") 1L else 2L]
    dashboard_rejection_probability(criterion, table$n[i], cutoff, null)
  }, numeric(1))
  freq <- dashboard_frequentist_power_curve(
    method, criterion, design_prior, n_min, n_max, delta, prob_threshold)
  answer$table <- cbind(table, data.frame("Bayesian boundary" = boundary, check.names = FALSE), freq[-1L])
  answer$frequentist <- dashboard_stable_scan(table$n, freq$Frequentist, target_assurance)
  design <- dashboard_window_design(design_prior, delta, criterion)
  answer$design_mean <- design$mean
  answer$design_side <- design$side
  answer$prior_side <- dashboard_window_design(analysis_prior, delta, criterion)$side
  answer
}

dashboard_scan_target_text <- function(target, ...) {
  whole <- dashboard_fmt_pct(target)
  detailed <- paste0(dashboard_fixed(target, 1L, 2L), "%")
  values <- c(...)
  misses <- values[values < target]
  precise <- any(vapply(misses, function(value) {
    dashboard_fmt_pct(value) == whole &&
      paste0(dashboard_fixed(value, 1L, 2L), "%") != detailed
  }, logical(1L)))
  fractional <- abs(target * 100 - round(target * 100)) > 1e-12
  if (precise || (length(misses) && fractional)) detailed else whole
}

dashboard_miss_percent <- function(value, target, target_text = NULL) {
  if (is.null(target_text)) target_text <- dashboard_scan_target_text(target, value)
  text <- if (grepl(".", target_text, fixed = TRUE)) {
    paste0(dashboard_fixed(value, 1L, 2L), "%")
  } else dashboard_fmt_pct(value)
  if (value < target && text == target_text) paste("just below", target_text) else text
}

dashboard_comparison_takeaway <- function(result, criterion, design_prior, n_min, n_max,
                                          target_assurance, delta, prob_threshold, ...) {
  b <- result$bayesian
  f <- result$frequentist
  target <- target_assurance
  t <- dashboard_scan_target_text(target, b$chance, f$chance)
  if (is.null(f)) {
    chance <- dashboard_miss_percent(b$chance, target, t)
    if (b$dipped) return(sprintf(
      "Bayesian assurance dips to %s at %d trials, short of %s.", chance, n_max, t))
    if (!b$stable) return(sprintf(
      "At %d trials, the chance of success is %s, short of the %s target.", b$n, chance, t))
    return(dashboard_sample_size_takeaway(b$n, b$chance, target, TRUE))
  }
  if (result$prior_side >= prob_threshold) return(sprintf(
    "The analysis prior is already %s certain before any data, so these trial counts are not comparable.",
    dashboard_fmt_pct(result$prior_side)
  ))
  if (is.numeric(design_prior) && result$design_side == 0) {
    relationship <- if (design_prior == delta) "equal to" else if (design_prior < delta) "below" else "above"
    goal <- if (criterion == "difference") "a difference" else "similarity"
    return(sprintf("Expected d′ is %s, %s the %s limit, so this study is not set up to confirm %s.",
                   dashboard_fmt_d(design_prior), relationship, dashboard_fmt_d(delta), goal))
  }
  nb <- dashboard_trials_label(b, n_min, n_max, target, t)
  nf <- dashboard_trials_label(f, n_min, n_max, target, t)
  miss <- function(row) {
    value <- dashboard_miss_percent(row$chance, target, t)
    if (row$dipped) sprintf("dips to %s at %d", value, n_max) else sprintf("reaches only %s by %d", value, n_max)
  }
  if (b$stable && f$stable) {
    if (b$n == f$n) return(sprintf(
      "Both approaches need %s trials to stay at or above %s through %d.", nb, t, n_max))
    difference <- if (nb == as.character(b$n) && nf == as.character(f$n)) {
      sprintf(" (%d %s)", abs(b$n - f$n), if (b$n < f$n) "fewer" else "more")
    } else ""
    return(sprintf(
      "Bayesian needs %s trials vs. %s Frequentist%s to hold %s through %d.", nb, nf, difference, t, n_max))
  }
  if (b$stable) return(sprintf("Bayesian holds %s from %s through %d trials; Frequentist %s.", t, nb, n_max, miss(f)))
  if (f$stable) return(sprintf("Frequentist holds %s from %s through %d trials; Bayesian %s.", t, nf, n_max, miss(b)))
  if (b$dipped || f$dipped) return(sprintf("Bayesian %s and Frequentist %s, short of %s.", miss(b), miss(f), t))
  best <- sprintf("By %d trials, Bayesian reaches only %s and Frequentist %s", n_max,
                  dashboard_miss_percent(b$chance, target, t), dashboard_miss_percent(f$chance, target, t))
  if (!is.numeric(design_prior) && result$design_side < target) return(sprintf(
    "%s; the design prior puts only %s on this goal.", best, dashboard_fmt_pct(result$design_side)))
  sprintf("%s, short of %s.", best, t)
}

dashboard_sample_size_table <- function(result, n_min, n_max, target) {
  rows <- list(Bayesian = result$bayesian, Frequentist = result$frequentist)
  rows <- Filter(Negate(is.null), rows)
  target_text <- dashboard_scan_target_text(target, vapply(rows, "[[", numeric(1), "chance"))
  do.call(rbind, lapply(names(rows), function(name) {
    row <- rows[[name]]
    chance <- dashboard_miss_percent(row$chance, target, target_text)
    cells <- data.frame(Approach = name, "Trials needed" = dashboard_trials_label(row, n_min, n_max, target, target_text),
                       "Chance at n" = if (row$stable) chance else sprintf("%s (n = %d)", chance, row$n),
                       check.names = FALSE)
    if (!is.null(result$frequentist)) {
      risk <- result$table[result$table$n == row$n, paste(name, "boundary")]
      cells[["Wrong call if d′ = δ"]] <- if (risk == 0) "0%" else dashboard_fmt_pct(risk)
    }
    cells
  }))
}

dashboard_history_study_size <- function(history, protocol, delta) {
  result <- dashboard_assurance_curve(protocol, "difference", history$map_prior,
    sensBayes::prior_half_normal(), 10L, 100L, 0.8, delta, 0.95, 1.2, 0.95)
  row <- dashboard_stable_scan(result$table$n, result$table$Assurance, 0.8)
  name <- names(dashboard_protocols)[match(protocol, dashboard_protocols)]
  if (row$stable) return(sprintf(
    "Planning with these past tests (using no history in the final analysis) needs %s %s trials to hold an 80%% chance of confirming d′ > %s through 100.",
    dashboard_trials_label(row, 10, 100, 0.8), name, dashboard_fmt_d(delta)))
  target_text <- dashboard_scan_target_text(0.8, row$chance)
  chance <- dashboard_miss_percent(row$chance, 0.8, target_text)
  if (row$dipped) return(sprintf(
    "Planning with these past tests dips to %s at 100 %s trials, short of %s.", chance, name, target_text))
  side <- dashboard_window_design(history$map_prior, delta, "difference")$side
  prefix <- sprintf("By 100 %s trials, planning with these past tests reaches only %s", name, chance)
  if (side < 0.8) return(sprintf(
    "%s (short of %s); the historical design prior gives only %s chance that d′ exceeds %s.",
    prefix, target_text, dashboard_fmt_pct(side), dashboard_fmt_d(delta)))
  paste0(prefix, ", short of ", target_text, ".")
}

dashboard_history_table <- function(fits, conflict, delta, level) {
  weights <- c(NA_real_, 1 - conflict$posterior_robust_weight, 1)
  do.call(rbind, lapply(seq_along(dashboard_history_models), function(i) {
    name <- dashboard_history_models[i]
    if (is.null(fits[[name]])) return(NULL)
    fit <- fits[[name]]
    interval <- sensBayes::hdi(fit, prob = level)
    row <- data.frame(Model = name, "d′" = dashboard_fmt_d(fit$mean),
                      interval = dashboard_fmt_interval(interval[1L], interval[2L]),
                      "Chance d′ > δ" = dashboard_fmt_pct(sensBayes::prob_different(fit, delta)),
                      "Weight on history" = if (is.na(weights[i])) "—" else if (weights[i] == 1) "100%" else dashboard_fmt_pct(weights[i]),
                      check.names = FALSE)
    names(row)[3L] <- paste(dashboard_fmt_level(level), "interval")
    row
  }))
}

dashboard_history_takeaway <- function(fits, conflict, delta, level) {
  guarded <- fits[[dashboard_history_models[2L]]]
  active <- if (is.null(guarded)) fits[[dashboard_history_models[3L]]] else guarded
  without <- fits[[dashboard_history_models[1L]]]
  prob <- dashboard_fmt_pct(sensBayes::prob_different(active, delta))
  if (conflict$level != "none") {
    if (is.null(guarded)) return(sprintf(
      "This result conflicts with past tests and the safeguard is off. The chance of a difference that matters is %s with them, %s without.",
      prob, dashboard_fmt_pct(sensBayes::prob_different(without, delta))))
    before <- dashboard_fmt_pct(1 - conflict$prior_robust_weight)
    after <- dashboard_fmt_pct(1 - conflict$posterior_robust_weight)
    if (conflict$weight_shift >= 0.10) {
      change <- if (conflict$level == "strong") "conflicts with past tests. The safeguard cuts" else
        "is at the edge of past tests. The safeguard lowers"
      return(sprintf("This result %s history’s weight from %s to %s, so the chance of a difference that matters is %s.",
                     change, before, after, prob))
    }
    return(sprintf("This result is unusual given past tests, but history still carries %s of the weight. Check that the past tests are comparable.", after))
  }
  yes <- sensBayes::hdi(active, prob = level)
  no <- sensBayes::hdi(without, prob = level)
  sprintf("No conflict with past tests. With them, the %s interval is %s; without them, it is %s.",
          dashboard_fmt_level(level), dashboard_fmt_interval(yes[1L], yes[2L]), dashboard_fmt_interval(no[1L], no[2L]))
}

dashboard_history_footnote <- function(count, sample, protocol, level, ess) {
  tests <- paste0(count, " past ", if (count == 1L) "test" else "tests", if (sample) " (sample data)" else "")
  if (level == "strong") return(paste0(tests, " · History agreement: Strong conflict"))
  name <- names(dashboard_protocols)[match(protocol, dashboard_protocols)]
  n <- floor(as.numeric(ess) + 0.5)
  equivalent <- if (isTRUE(attr(ess, "capped"))) paste("more than 500", name, "trials") else
    if (n == 0) paste("less than 1", name, "trial") else
      paste("about", n, name, if (n == 1L) "trial" else "trials")
  agreement <- if (level == "none") "Consistent" else "Mild tension"
  paste0(tests, " · Before this result, history was worth ", equivalent, " · History agreement: ", agreement)
}

dashboard_history_code <- function(studies, safeguard, correct, total, protocol, delta, level) {
  input <- paste(capture.output(dput(studies)), collapse = "\n")
  paste(
    "library(sensBayes)", paste0("studies <- ", input),
    sprintf("history <- prior_from_history(studies, robust_weight = %s)", safeguard),
    sprintf("conflict <- prior_conflict(history, %d, %d, %s)", correct, total, deparse(protocol)),
    'priors <- list("No history" = prior_half_normal(), "History, no safeguard" = history$map_prior)',
    'if (history$robust_weight > 0) priors[["History with safeguard"]] <- history$prior',
    "for (model in names(priors)) {",
    sprintf("  fit <- discrim_bayes(%d, %d, method = %s, dprime_prior = priors[[model]])", correct, total, deparse(protocol)),
    sprintf("  print(list(model = model, mean = fit$mean, interval = hdi(fit, prob = %s), probability = prob_different(fit, %s)))", level, delta),
    "}", "print(conflict)", sep = "\n"
  )
}

dashboard_sample_size_code <- function(options) {
  paste(dashboard_helpers_source, dashboard_code_call("comparison <- dashboard_sample_size_comparison", options),
        "print(comparison$table)", sep = "\n")
}

dashboard_plot_comparison_lines <- function(curves, colors, styles, x_label, y_label,
                                            xlim, horizontal = NULL, vertical = NULL) {
  keys <- intersect(names(colors), unique(curves$series))
  ylim <- if (is.null(horizontal)) c(0, max(curves$y[curves$x <= xlim[2L]])) else c(0, 1)
  labels <- keys
  if (!is.null(horizontal)) labels <- c(labels, "target")
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    columns <- if (!is.null(vertical) && grDevices::dev.size("in")[1L] < 5.3) 1L else 2L
    figure <- ggplot2::ggplot()
    for (name in keys) {
      subset <- curves[curves$series == name, , drop = FALSE]
      if (nrow(subset) > 1L) {
        figure <- figure + ggplot2::geom_line(
          data = subset, ggplot2::aes(.data$x, .data$y, color = .data$series, linetype = .data$series),
          linewidth = 0.95)
      } else {
        figure <- figure + ggplot2::geom_point(
          data = subset, ggplot2::aes(.data$x, .data$y, color = .data$series), size = 2)
      }
    }
    if (!is.null(horizontal)) {
      target <- data.frame(y = horizontal, series = "target")
      figure <- figure + ggplot2::geom_hline(data = target, show.legend = TRUE,
        ggplot2::aes(yintercept = .data$y, color = .data$series, linetype = .data$series)) +
        ggplot2::scale_y_continuous(labels = function(p) paste0(round(100 * p), "%"))
    }
    if (!is.null(vertical)) {
      label_y <- 1.03 * ylim[2L]
      ylim[2L] <- 1.12 * ylim[2L]
      figure <- figure + ggplot2::geom_vline(xintercept = vertical,
        linetype = "dotted", color = dashboard_amber) +
        ggplot2::annotate("text", x = vertical, y = label_y, label = "matters", size = 4.3,
                          color = dashboard_amber, vjust = 0, hjust = if (vertical > mean(xlim)) 1 else 0)
    }
    figure <- figure + ggplot2::coord_cartesian(xlim = xlim, ylim = ylim) +
      ggplot2::labs(x = x_label, y = y_label, color = NULL, linetype = NULL) +
      dashboard_plot_theme() + ggplot2::scale_colour_manual(values = colors, breaks = labels) +
      ggplot2::scale_linetype_manual(values = styles, breaks = labels) +
      ggplot2::guides(colour = ggplot2::guide_legend(ncol = columns),
                     linetype = ggplot2::guide_legend(ncol = columns)) +
      ggplot2::theme(legend.key.width = grid::unit(17, "pt"),
                     legend.text = ggplot2::element_text(size = 12))
    print(figure)
    return(invisible(figure))
  }
  key_width <- max(graphics::strwidth(labels, units = "inches")) + 5 * graphics::par("cin")[1L]
  columns <- if (2 * key_width <= graphics::par("pin")[1L]) 2L else 1L
  top <- ylim[2L] * (1 + 0.18 * ceiling(length(labels) / columns))
  graphics::plot(xlim, c(0, top), type = "n", xlab = x_label, ylab = y_label,
                 yaxt = if (is.null(horizontal)) "s" else "n", cex = 1)
  if (!is.null(horizontal)) {
    ticks <- seq(0, 1, by = 0.25)
    graphics::axis(2, at = ticks, labels = paste0(ticks * 100, "%"), las = 1)
    graphics::abline(h = horizontal, col = dashboard_amber, lty = 3, lwd = 2.2)
  }
  if (!is.null(vertical)) {
    graphics::segments(vertical, 0, vertical, ylim[2L], col = dashboard_amber, lty = 3, lwd = 2)
    graphics::text(vertical, ylim[2L], "matters", col = dashboard_amber,
                   adj = c(if (vertical > mean(xlim)) 1 else 0, 0.5))
  }
  for (name in keys) {
    subset <- curves[curves$series == name, , drop = FALSE]
    graphics::lines(subset$x, subset$y, col = colors[name], lty = styles[name],
                    type = if (nrow(subset) > 1L) "l" else "p", lwd = 2)
  }
  graphics::legend("top", labels, col = colors[labels], lty = styles[labels],
                   ncol = columns, cex = 1, bty = "n", lwd = 2, seg.len = 1.4)
  invisible(curves)
}

dashboard_plot_history <- function(fits, delta, priors = NULL) {
  plot_order <- dashboard_history_models[c(2L, 1L, 3L)]
  palette <- stats::setNames(c(dashboard_teal, dashboard_slate, "#4c51bf"), plot_order)
  styles <- stats::setNames(c(1, 2, 3), plot_order)
  curves <- lapply(intersect(plot_order, names(fits)), function(name) {
    fit <- fits[[name]]
    data.frame(x = fit$d_grid, y = fit$d_pdf, series = name)
  })
  upper <- max(delta * 1.10, vapply(fits, function(fit) fit$mean + 4 * fit$sd, numeric(1)))
  overlay_labels <- stats::setNames(
    c("With safeguard (before data)", "No safeguard (before data)"), plot_order[c(1L, 3L)])
  for (name in intersect(names(overlay_labels), names(priors))) {
    prior <- priors[[name]]
    bounds <- c(0, 8)
    d <- sort(unique(c(seq(0, 8, length.out = 401L), dashboard_prior_edges(prior, bounds))))
    nodes <- dashboard_weighted_design(prior, bounds, dashboard_prior_edges(prior, bounds))
    mean <- sum(nodes$x * nodes$w)
    upper <- max(upper, mean + 4 * sqrt(sum(nodes$w * (nodes$x - mean)^2)))
    label <- overlay_labels[[name]]
    curves[[length(curves) + 1L]] <- data.frame(
      x = d, y = dashboard_prior_density(d, prior, bounds), series = label)
    palette[label] <- palette[name]
    styles[label] <- 4
  }
  dashboard_plot_comparison_lines(do.call(rbind, curves), palette, styles, "d′", "Density",
                                  c(0, min(8, upper)), vertical = delta)
}

dashboard_plot_sample_size <- function(result, target) {
  table <- result$table
  curves <- data.frame(x = table$n, y = table$Bayesian, series = "Bayesian")
  if (!is.null(result$frequentist)) {
    curves <- rbind(curves, data.frame(x = table$n, y = table$Frequentist, series = "Frequentist"))
  }
  dashboard_plot_comparison_lines(
    curves, c(Bayesian = dashboard_teal, Frequentist = dashboard_slate, target = dashboard_amber),
    c(Bayesian = 1L, Frequentist = 2L, target = 3L), "Trials", "Chance of success",
    range(table$n) + if (nrow(table) == 1L) c(-0.5, 0.5) else 0, horizontal = target)
}


dashboard_sampling_value <- function(value, label, lower, upper) {
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value) ||
      value != floor(value) || value < lower || value > upper) {
    stop(sprintf("%s must be a whole number from %d to %d.", label, lower, upper))
  }
  as.integer(value)
}

dashboard_ranking_sample <- paste0(
  "ranking,count\nA;B;C,16\nA;C;B,8\nB;A;C,4\nB;C;A,2\nC;A;B,1\nC;B;A,1\n"
)

dashboard_ranking_published <- c(
  "Ennis & Ennis (2013) Table 3" = "ennis2013_table3",
  "McKeon single gifts" = "mckeon_gifts"
)

dashboard_ranking_presets <- function() {
  output <- list(
    "Three-product test" = dashboard_parse_ranking_csv(dashboard_ranking_sample),
    "Unanimous ranking" = dashboard_parse_ranking_csv("ranking,count\nA;B;C,30\n")
  )
  for (name in names(dashboard_ranking_published)) {
    data <- getExportedValue("sensBayes", dashboard_ranking_published[[name]])()
    output[[name]] <- list(
      rankings = lapply(seq_len(nrow(data$rankings)), function(i) data$rankings[i, ]),
      counts = data$counts, weights = rep(1, length(data$counts)),
      products = data$products, subjects = NULL
    )
  }
  paths <- c("ABC", "ACB", "ABC", "BAC", "ABC", "ACB", "ABC", "BAC", "ACB", "ABC",
             "BAC", "ABC", "ABC", "ACB", "ACB", "CAB", "ABC", "BAC", "BCA", "ABC",
             "BAC", "ACB", "BCA")
  counts <- c(5, 1, 4, 2, 4, 2, 5, 1, 4, 2, 4, 2, 3, 3, 5, 1, 6, 3, 3, 4, 2, 3, 3)
  output[["Subject panel (hierarchical)"]] <- list(
    rankings = strsplit(paths, ""), counts = as.integer(counts), weights = rep(1, 23),
    products = c("A", "B", "C"), subjects = sprintf("P%02d", rep(1:12, c(rep(2, 8), 1, 2, 2, 2)))
  )
  output
}

dashboard_ranking_block_keys <- function(data) {
  vapply(data$rankings, function(path) {
    paste(sort(match(path, data$products)), collapse = ",")
  }, character(1L))
}

dashboard_csv_tokens <- function(text) {
  pattern <- '"[^"]*(?:""[^"]*)*"|[^",\\r\\n]+|\\r\\n|[,"\\r\\n]'
  regmatches(text, gregexpr(pattern, text, perl = TRUE))[[1L]]
}

dashboard_ranking_csv_rows <- function(text) {
  tokens <- dashboard_csv_tokens(text)
  invalid <- function() stop("Ranking CSV must be valid UTF-8 CSV.", call. = FALSE)
  rows <- vector("list", 2001L)
  n <- 0L
  row <- character()
  field <- NULL
  save_row <- function() {
    n <<- n + 1L
    if (n > length(rows)) stop("Ranking CSV must have 1 to 2,000 rows.", call. = FALSE)
    rows[[n]] <<- if (length(row) || !is.null(field)) c(row, if (is.null(field)) "" else field) else character()
  }
  for (token in tokens) {
    if (token == ",") {
      row <- c(row, if (is.null(field)) "" else field)
      if (length(row) > 4L) invalid()
      field <- NULL
    } else if (token %in% c("\r", "\n", "\r\n")) {
      if (n == 0L || length(row) || !is.null(field)) save_row()
      row <- character()
      field <- NULL
    } else {
      if (!is.null(field) || token == '"') invalid()
      field <- if (startsWith(token, '"')) {
        gsub('""', '"', substr(token, 2L, nchar(token) - 1L), fixed = TRUE)
      } else token
      if (nchar(field) > 131072L)
        stop("Ranking CSV fields must be at most 131,072 characters.", call. = FALSE)
    }
  }
  if (length(row) || !is.null(field)) save_row()
  rows[seq_len(n)]
}

dashboard_parse_ranking_csv <- function(text) {
  if (!is.raw(text) && (!is.character(text) || length(text) != 1L || is.na(text))) {
    stop("Ranking CSV must be valid UTF-8 CSV.", call. = FALSE)
  }
  raw <- if (is.raw(text)) text else charToRaw(enc2utf8(text))
  if (length(raw) > 1000000L) stop("Ranking CSV must be at most 1 MB.", call. = FALSE)
  if (any(raw == as.raw(0))) stop("Ranking CSV must not contain NUL bytes.", call. = FALSE)
  text <- rawToChar(raw)
  Encoding(text) <- "UTF-8"
  if (is.na(iconv(text, from = "UTF-8", to = "UTF-8"))) {
    stop("Ranking CSV must be valid UTF-8 CSV.", call. = FALSE)
  }
  text <- sub("^\ufeff", "", text)
  records <- dashboard_ranking_csv_rows(text)
  header <- if (length(records)) records[[1L]] else character()
  if (!"ranking" %in% header || anyDuplicated(header) ||
      length(setdiff(header, c("ranking", "count", "weight", "subject_id")))) {
    stop("Use one ranking column and optional count, weight, subject_id columns.", call. = FALSE)
  }
  records <- records[-1L]
  n <- length(records)
  if (n < 1L) stop("Ranking CSV must have 1 to 2,000 rows.", call. = FALSE)
  if (any(lengths(records) != length(header))) {
    stop("Ranking CSV rows must match the header.", call. = FALSE)
  }
  rows <- as.data.frame(do.call(rbind, records), stringsAsFactors = FALSE)
  names(rows) <- header
  strip <- function(x) trimws(x, whitespace =
    "[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]")
  paths <- lapply(seq_len(n), function(i) {
    path <- rows$ranking[i]
    if (grepl("[\r\n]", path) || (grepl(";", path, fixed = TRUE) && grepl("|", path, fixed = TRUE))) {
      stop("Use one separator (; or |) and no line breaks in row ", i, ".", call. = FALSE)
    }
    items <- strip(strsplit(path, "[;|]")[[1L]])
    if (grepl("[;|]$", path) || length(items) < 2L || length(items) > 12L ||
        any(!nzchar(items)) || anyDuplicated(items)) {
      stop("Row ", i, " needs 2 to 12 distinct, nonblank products.", call. = FALSE)
    }
    items
  })
  count <- if ("count" %in% header) strip(rows$count) else rep("1", n)
  digits <- sub("^0+", "", count)
  if (any(!grepl("^[0-9]+$", count)) || any(nchar(digits) > 10L)) {
    stop("Count must be an integer from 0 to 2147483647.", call. = FALSE)
  }
  counts <- as.numeric(ifelse(nzchar(digits), digits, "0"))
  if (any(counts > .Machine$integer.max)) {
    stop("Count must be an integer from 0 to 2147483647.", call. = FALSE)
  }
  weight <- if ("weight" %in% header) strip(rows$weight) else rep("1", n)
  decimal <- "^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][+-]?[0-9]+)?$"
  if (any(!grepl(decimal, weight))) stop("Weight must be finite and nonnegative.", call. = FALSE)
  weights <- as.numeric(weight)
  if (any(weights == 0 & grepl("[1-9]", sub("[eE].*$", "", weight)))) {
    stop("Nonzero ranking weight is too small to represent.", call. = FALSE)
  }
  mass <- counts * weights
  if (any(!is.finite(weights) | weights < 0 | !is.finite(mass))) {
    stop("Weight must be finite and nonnegative.", call. = FALSE)
  }
  subjects <- NULL
  if ("subject_id" %in% header) {
    subjects <- strip(rows$subject_id)
    if (any(!nzchar(subjects) | grepl("[\r\n]", rows$subject_id))) {
      stop("subject_id must be nonblank and contain no line breaks.", call. = FALSE)
    }
  }
  active <- mass > 0
  if (!any(active)) stop("Ranking CSV needs at least one row with positive effective weight.", call. = FALSE)
  if (!is.finite(sum(mass)) || sum(mass) > 1e15) {
    stop("Total effective weight must be finite and at most 1e15.", call. = FALSE)
  }
  data <- list(rankings = paths[active], counts = as.integer(counts[active]),
               weights = weights[active], products = unique(unlist(paths[active])),
               subjects = subjects[active])
  if (length(data$products) > 20L) stop("The Ranking tab supports up to 20 active products.", call. = FALSE)
  sizes <- lengths(data$rankings)[!duplicated(dashboard_ranking_block_keys(data))]
  if (sum(factorial(sizes[sizes <= 8L])) > 50000L) {
    stop("The prediction workload exceeds 50,000 permutations. Use smaller blocks.", call. = FALSE)
  }
  data
}

dashboard_ranking_csv <- function(data) {
  quote_cell <- function(x) {
    ifelse(grepl("[,\"\r\n]", x), paste0('"', gsub('"', '""', x, fixed = TRUE), '"'), x)
  }
  header <- "ranking,count,weight"
  rows <- paste(
    quote_cell(vapply(data$rankings, paste, character(1L), collapse = ";")),
    data$counts, sprintf("%.17g", data$weights), sep = ","
  )
  if (!is.null(data$subjects)) {
    header <- paste0(header, ",subject_id")
    rows <- paste(rows, quote_cell(data$subjects), sep = ",")
  }
  paste0(paste(c(header, rows), collapse = "\n"), "\n")
}

dashboard_ranking_reference_choices <- function(products) {
  keys <- stats::setNames(products, paste0("item:", seq_along(products) - 1L))
  if (!"mean" %in% products) {
    label <- "Mean (zero-sum)"
    if (label %in% products) label <- "Zero-sum centering (average = 0)"
    while (label %in% products) label <- paste0(label, " [centering]")
    keys["center:mean"] <- label
  }
  keys
}

dashboard_ranking_tier <- function(data, dependency, hierarchical, draws = NULL) {
  sizes <- lengths(data$rankings)
  if (!dependency %in% c("equal", "free")) stop("Choose Equal or Free rank dependency.", call. = FALSE)
  if (dependency == "free" && (length(unique(sizes)) != 1L || min(sizes) < 3L)) {
    stop("Free rank dependency requires one active block size of at least 3.", call. = FALSE)
  }
  if (!is.null(draws)) dashboard_sampling_value(draws, "Draws per chain", 2L, 5000L)
  groups <- dashboard_ranking_block_keys(data)
  if (hierarchical) {
    if (length(unique(data$subjects)) < 2L) {
      stop("Subject-level variation needs at least two active subjects.", call. = FALSE)
    }
    groups <- paste(match(data$subjects, unique(data$subjects)), groups, sep = ":")
  }
  sizes <- sizes[!duplicated(groups)]
  if (sum(sizes * (sizes - 1L) * 2^(sizes - 2L)) > 250000L) {
    stop("The likelihood exceeds 250,000 DP transitions. Use blocks of 8 items or fewer.", call. = FALSE)
  }
  if (length(data$products) <= 3L && dependency == "equal" && !hierarchical) 1L else 2L
}

dashboard_ranking_options <- function(order = "low_to_high", dependency = "equal",
                                      reference_key = "item:0", prior_sd = 2.5, delta = .5,
                                      level = .95, hierarchical = FALSE, concentration = 2,
                                      sigma = .5) {
  list(order = order, dependency = dependency, reference_key = reference_key, prior_sd = prior_sd,
       delta = delta, level = level, hierarchical = hierarchical, concentration = concentration, sigma = sigma)
}

dashboard_ranking_mle_arguments <- function(data, options) {
  if (!options$order %in% c("low_to_high", "high_to_low")) stop("Choose a valid rank order.")
  if (!is.numeric(options$delta) || length(options$delta) != 1L ||
      !is.finite(options$delta) || options$delta <= 0) {
    stop("Smallest d′ that matters must be positive and finite.", call. = FALSE)
  }
  if (!is.numeric(options$level) || length(options$level) != 1L ||
      !is.finite(options$level) || options$level < .5 || options$level > .99) {
    stop("Interval level must lie between 50 and 99 percent.", call. = FALSE)
  }
  products <- data$products
  choices <- dashboard_ranking_reference_choices(products)
  if (!options$reference_key %in% names(choices)) stop("Choose a reference from the current products.")
  reference <- choices[[options$reference_key]]
  if (options$reference_key == "center:mean") {
    reference <- "mean"
  } else if (reference == "mean") {
    products <- c(reference, setdiff(products, reference))
    reference <- NULL
  }
  list(rankings = data$rankings, counts = data$counts, weights = data$weights,
               products = products, order = options$order, reference = reference,
               dependency = options$dependency,
               delta = options$delta, conf_level = options$level)
}

dashboard_ranking_arguments <- function(data, options) {
  positive <- function(x, name) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x <= 0) {
      stop(name, " must be positive and finite.", call. = FALSE)
    }
  }
  positive(options$prior_sd, "Contrast prior SD")
  if (options$dependency == "free") positive(options$concentration, "Threshold concentration")
  if (options$hierarchical) positive(options$sigma, "Between-subject SD prior scale")
  args <- dashboard_ranking_mle_arguments(data, options)
  args$hdi_prob <- args$conf_level
  args$conf_level <- NULL
  args$r_concentration <- options$concentration
  prior <- sensBayes::prior_normal(0, options$prior_sd)
  if (options$hierarchical) {
    args$subject_id <- data$subjects
    args$mu_prior <- prior
    args$sigma_prior <- sensBayes::prior_half_normal(options$sigma)
  } else args$dprime_prior <- prior
  args
}

dashboard_fit_ranking <- function(data, options, sampling) {
  runner <- if (options$hierarchical) sensBayes::hierarchical_ranking_bayes else sensBayes::ranking_bayes
  do.call(runner, c(dashboard_ranking_arguments(data, options), sampling))
}

dashboard_ranking_cmdstan_status <- function(
  path = function() cmdstanr::cmdstan_path(),
  version = function() cmdstanr::cmdstan_version(error_on_NA = TRUE),
  installed = requireNamespace("cmdstanr", quietly = TRUE)
) {
  if (!installed) return(FALSE)
  tryCatch({
    root <- path()
    compiler <- if (.Platform$OS.type == "windows") "stanc.exe" else "stanc"
    is.character(root) && length(root) == 1L && nzchar(root) && dir.exists(root) &&
      file.exists(file.path(root, "bin", compiler)) && !anyNA(version())
  }, error = function(e) FALSE, warning = function(w) FALSE)
}

dashboard_ranking_code <- function(data, options, sampling, preset,
                                   comparison = FALSE, mle_only = FALSE) {
  prefix <- ""
  published <- preset %in% names(dashboard_ranking_published)
  if (published) {
    prefix <- paste0("data <- sensBayes::", dashboard_ranking_published[[preset]], "()\n")
  }
  call <- function(name, runner, args) {
    if (published) {
      args$rankings <- quote(data$rankings)
      args$counts <- quote(data$counts)
    }
    paste0(name, " <- ", dashboard_code_call(paste0("sensBayes::", runner), args),
           "\nprint(", name, "$product_summary)")
  }
  terms <- character()
  if (!mle_only) {
    runner <- if (options$hierarchical) "hierarchical_ranking_bayes" else "ranking_bayes"
    terms <- call("fit", runner, c(dashboard_ranking_arguments(data, options), sampling))
  }
  if ((comparison || mle_only) && !options$hierarchical) {
    terms <- c(terms, call("mle", "ranking_mle", dashboard_ranking_mle_arguments(data, options)))
  }
  paste0(prefix, paste(terms, collapse = "\n\n"))
}

dashboard_ranking_takeaway <- function(fit, data) {
  tab <- fit$product_summary[match(fit$products, fit$product_summary$product), ]
  ordered <- tab[order(-tab$mean, method = "radix"), ]
  lead <- ordered[1L, ]
  second <- ordered[2L, ]
  gap <- lead$mean - second$mean
  best <- tab$product[max(tab$prob_best) - tab$prob_best <= 1e-12]
  ties <- if (length(best) > 1L) best else tab$product[lead$mean - tab$mean <= .01]
  if (length(ties) > 1L) {
    text <- paste0("Top products are closely tied (", paste(ties, collapse = ", "), ").")
  } else {
    centered <- identical(fit$reference, "mean") && !"mean" %in% fit$products
    comparison <- if (centered) "the mean product location" else fit$reference
    difference <- lead$mean
    if (!centered && lead$product == fit$reference) {
      comparison <- second$product
      difference <- gap
    }
    text <- paste0(lead$product, " is ", dashboard_fmt_d(difference), " d′ above ", comparison,
                   " and has a ", dashboard_fmt_pct(lead$prob_best), " chance of being best.")
  }
  if (length(unique(data$rankings)) == 1L) {
    text <- paste0(text, " All observed rankings agree. The prior scale helps determine the finite estimates.")
  }
  if (!is.null(fit$tau_mu_summary)) {
    text <- paste0(text, " Between-subject SD is ", dashboard_fmt_d(fit$tau_mu_summary$mean[1L]), " d′.")
  }
  text
}

dashboard_ranking_preview <- function(data) {
  i <- seq_len(min(12L, length(data$rankings)))
  out <- data.frame(Ranking = vapply(data$rankings[i], paste, character(1L), collapse = ";"),
                    Count = as.character(data$counts[i]), Weight = sprintf("%.6g", data$weights[i]))
  if (!is.null(data$subjects)) out$Subject <- data$subjects[i]
  out
}

dashboard_ranking_summary_table <- function(fit, level) {
  t <- fit$product_summary
  output <- data.frame(Product = t$product,
    "Mean d′" = vapply(t$mean, dashboard_fmt_d, character(1L)),
    SD = vapply(t$sd, dashboard_fmt_d, character(1L)), interval = mapply(dashboard_fmt_interval, t$hdi_low, t$hdi_high),
    "Chance best" = vapply(t$prob_best, dashboard_fmt_pct, character(1L)), check.names = FALSE)
  names(output)[4L] <- paste(dashboard_fmt_level(level), "interval")
  output
}

dashboard_ranking_tau_table <- function(tab, level) {
  output <- data.frame(
    Mean = vapply(tab$mean, dashboard_fmt_d, character(1L)),
    SD = vapply(tab$sd, dashboard_fmt_d, character(1L)),
    Median = vapply(tab$median, dashboard_fmt_d, character(1L)),
    interval = mapply(dashboard_fmt_interval, tab$hdi_low, tab$hdi_high))
  names(output)[4L] <- paste(dashboard_fmt_level(level), "interval")
  output
}

dashboard_ranking_pairwise_table <- function(fit, level) {
  t <- fit$pairwise_summary
  output <- data.frame(Pair = paste(t$product_a, "−", t$product_b),
    "Mean d′" = vapply(t$mean, dashboard_fmt_d, character(1L)),
    interval = mapply(dashboard_fmt_interval, t$hdi_low, t$hdi_high),
    "Chance A > B" = vapply(t$prob_greater, dashboard_fmt_pct, character(1L)),
    "Chance |d′| > δ" = vapply(t$prob_different, dashboard_fmt_pct, character(1L)),
    "Chance |d′| ≤ δ" = vapply(t$prob_similar, dashboard_fmt_pct, character(1L)), check.names = FALSE)
  names(output)[3L] <- paste(dashboard_fmt_level(level), "interval")
  output
}

dashboard_ranking_prediction_table <- function(fit) {
  t <- fit$predicted_probs
  if (!nrow(t)) return(NULL)
  t <- utils::head(t[order(-t$probability, method = "radix"), ], 12L)
  data.frame(Ranking = vapply(t$permutation, paste, character(1L), collapse = "; "),
             Probability = vapply(t$probability, dashboard_fmt_pct, character(1L)))
}

dashboard_use_ggplot2 <- function() {
  !isTRUE(getOption("sensBayes.dashboard_disable_ggplot2")) && requireNamespace("ggplot2", quietly = TRUE)
}

dashboard_ranking_axis_labels <- function(labels) {
  limit <- 29L
  shorten <- function(label, width) {
    n <- nchar(label)
    if (n <= width) return(label)
    paste0(substr(label, 1L, width %/% 2L), "…",
           substr(label, n - (width - 1L) %/% 2L + 1L, n))
  }
  collisions <- function(x) which(duplicated(x) | duplicated(x, fromLast = TRUE))
  shown <- ifelse(nchar(labels) > limit, paste0(substr(labels, 1L, limit - 1L), "…"), labels)
  for (i in collisions(shown)) shown[i] <- shorten(labels[i], limit)

  # Reserve every existing label before numbering the remaining collisions.
  reserved <- shown
  for (i in collisions(shown)) {
    number <- 1L
    repeat {
      suffix <- paste0(" (", number, ")")
      candidate <- paste0(shorten(labels[i], limit - nchar(suffix)), suffix)
      if (!candidate %in% reserved) break
      number <- number + 1L
    }
    shown[i] <- candidate
    reserved <- c(reserved, candidate)
  }
  shown
}

dashboard_ranking_forest_height <- function(m) max(265L, 26L * m + 100L)
dashboard_ranking_heatmap_height <- function(m) max(275L, 24L * m + 104L)

dashboard_plot_ranking_forest <- function(fit) {
  tab <- fit$product_summary[order(fit$product_summary$mean, method = "radix"), ]
  tab$position <- seq_len(nrow(tab))
  short <- dashboard_ranking_axis_labels(fit$products)
  labels <- short[match(tab$product, fit$products)]
  centered <- identical(fit$reference, "mean") && !"mean" %in% fit$products
  tab$color <- ifelse(!centered & tab$product == fit$reference, dashboard_slate, dashboard_teal)
  if (dashboard_use_ggplot2()) {
    return(ggplot2::ggplot(tab, ggplot2::aes(.data$mean, .data$position)) +
      ggplot2::geom_vline(xintercept = 0, colour = dashboard_slate, linetype = "dashed") +
      ggplot2::geom_segment(ggplot2::aes(x = .data$hdi_low, xend = .data$hdi_high,
                                         yend = .data$position), colour = dashboard_teal) +
      ggplot2::geom_point(ggplot2::aes(colour = .data$color), size = 2.5) +
      ggplot2::scale_colour_identity() +
      ggplot2::scale_y_continuous(breaks = tab$position, labels = labels) +
      ggplot2::labs(x = "Product location (d′)", y = NULL) + dashboard_plot_theme())
  }
  old <- graphics::par(mar = c(4, min(16, 2 + max(nchar(labels)) * .5), 1, 1))
  on.exit(graphics::par(old), add = TRUE)
  graphics::plot(tab$mean, tab$position, type = "n", yaxt = "n", ylab = "",
                 xlab = "Product location (d′)", xlim = range(0, tab$hdi_low, tab$hdi_high))
  graphics::axis(2L, at = tab$position, labels = labels, las = 1L, gap.axis = -1)
  graphics::abline(v = 0, col = dashboard_slate, lty = 2L)
  graphics::segments(tab$hdi_low, tab$position, tab$hdi_high, tab$position, col = dashboard_teal)
  graphics::points(tab$mean, tab$position, col = tab$color, pch = 19L)
  invisible(tab)
}

dashboard_ranking_heatmap_colors <- function(values) {
  start <- c(244, 248, 249)
  end <- c(31, 98, 112)
  rgb <- round(outer(values, end - start) + matrix(start, nrow = length(values), ncol = 3L, byrow = TRUE))
  srgb <- rgb / 255
  linear <- ifelse(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055)^2.4)
  light <- drop(linear %*% c(.2126, .7152, .0722))
  black <- (light + .05) / .05
  white <- 1.05 / (light + .05)
  data.frame(fill = grDevices::rgb(rgb[,1], rgb[,2], rgb[,3], maxColorValue = 255),
             foreground = ifelse(black >= white, "#000000", "#ffffff"),
             contrast = pmax(black, white))
}

dashboard_plot_ranking_heatmap <- function(fit) {
  z <- fit$rank_probabilities
  labels <- rownames(z)
  if (is.null(labels)) labels <- fit$products
  short <- dashboard_ranking_axis_labels(fit$products)
  labels <- short[match(labels, fit$products)]
  m <- nrow(z)
  ranks <- if (m <= 12L) seq_len(m) else c(1L, seq.int(4L, m, by = 4L))
  tab <- expand.grid(position = seq_len(m), rank = seq_len(m))
  tab$position <- m + 1L - tab$position
  values <- as.vector(z)
  colors <- dashboard_ranking_heatmap_colors(values)
  tab <- cbind(tab, colors, label = sprintf("%.0f%%", 100 * values))
  if (dashboard_use_ggplot2()) {
    figure <- ggplot2::ggplot(tab, ggplot2::aes(.data$rank, .data$position)) +
      ggplot2::geom_tile(ggplot2::aes(fill = .data$fill)) +
      ggplot2::scale_fill_identity() + ggplot2::scale_colour_identity() +
      ggplot2::scale_x_continuous(breaks = ranks, expand = c(0, 0)) +
      ggplot2::scale_y_continuous(breaks = seq_len(m), labels = rev(labels), expand = c(0, 0)) +
      ggplot2::labs(x = "Rank (1 is best)", y = NULL) + dashboard_plot_theme() +
      ggplot2::theme(axis.text.x = ggplot2::element_text(size = 9))
    if (m <= 12L) {
      figure <- figure + ggplot2::geom_text(ggplot2::aes(label = .data$label,
                                                       colour = .data$foreground),
                                           size = if (m > 8L) 2.2 else 3.4)
    }
    return(figure)
  }
  old <- graphics::par(mar = c(4, min(16, 2 + max(nchar(labels)) * .5), 1, 1))
  on.exit(graphics::par(old), add = TRUE)
  palette <- unique(tab$fill)
  image_values <- t(matrix(match(tab$fill, palette), m, m)[m:1L, , drop = FALSE])
  graphics::image(seq_len(m), seq_len(m), image_values, col = palette,
                  breaks = seq(.5, length(palette) + .5), axes = FALSE,
                  xlab = "Rank (1 is best)", ylab = "")
  graphics::axis(1L, at = ranks, cex.axis = .8)
  graphics::axis(2L, at = seq_len(m), labels = rev(labels), las = 1L, cex.axis = .85)
  if (m <= 12L) graphics::text(tab$rank, tab$position, tab$label, col = tab$foreground,
                               cex = if (m > 8L) .62 else .9)
  invisible(tab)
}


dashboard_ranking_pooling_note <- paste(
  "Pooled MLE standard errors and p-values treat repeated rankings from the same",
  "subject as independent."
)
dashboard_ranking_aggregate_note <- paste(
  "Frequentist MLE applies to aggregate ranking models; uncheck",
  "'Fit subject-level variation' to compare."
)

dashboard_ranking_mle_key <- function(data, options) {
  list(data = data, options = options[c("order", "dependency", "reference_key", "delta", "level")])
}

dashboard_fit_ranking_mle <- function(data, options) {
  withCallingHandlers(
    do.call(sensBayes::ranking_mle, dashboard_ranking_mle_arguments(data, options)),
    warning = function(w) {
      if (startsWith(conditionMessage(w), "Weighted rankings use a pseudo-likelihood")) {
        invokeRestart("muffleWarning")
      }
    }
  )
}

dashboard_mle_fmt <- function(value) {
  if (is.finite(value)) dashboard_fmt_d(value) else "—"
}

dashboard_mle_interval <- function(low, high) {
  if (all(is.finite(c(low, high)))) dashboard_fmt_interval(low, high) else "—"
}

dashboard_mle_p <- function(value) {
  if (is.finite(value)) dashboard_fmt_p(value) else "—"
}

dashboard_ranking_mle_takeaway <- function(fit) {
  tab <- fit$product_summary[match(fit$products, fit$product_summary$product), ]
  leader <- which.max(tab$estimate)
  high <- tab$estimate[leader]
  tied <- tab$product[high - tab$estimate <= .01]
  if (length(tied) > 1L) {
    return(paste0("Top products are closely tied by MLE (", paste(tied, collapse = ", "), ")."))
  }
  prefix <- paste("MLE", dashboard_fmt_level(fit$conf_level), "CI")
  name <- tab$product[leader]
  if (identical(name, fit$reference) && fit$reference %in% fit$products) {
    runner <- which.max(replace(tab$estimate, leader, -Inf))
    second <- tab$product[runner]
    pairs <- fit$pairwise_summary
    ix <- (pairs$product_a == name & pairs$product_b == second) |
      (pairs$product_b == name & pairs$product_a == second)
    row <- pairs[ix, ]
    direction <- if (row$product_a == name) 1 else -1
    ci <- sort(direction * c(row$ci_low, row$ci_high))
    return(sprintf("%s leads %s by %s d′ (%s %s).", name, second,
                   dashboard_fmt_d(direction * row$estimate), prefix,
                   dashboard_fmt_interval(ci[1L], ci[2L])))
  }
  ref <- if (fit$reference %in% fit$products) fit$reference else "the mean product location"
  sprintf("%s is %s d′ above %s (%s %s).", name, dashboard_fmt_d(high), ref, prefix,
          dashboard_fmt_interval(tab$ci_low[leader], tab$ci_high[leader]))
}

dashboard_ranking_mle_caption <- function(fit) {
  if (is.null(fit) || !fit$converged) return("")
  if (fit$is_weighted_likelihood) {
    return(paste("Weighted rankings use a pseudo-likelihood.",
                 "The standard errors and intervals are model-based."))
  }
  if (is.finite(fit$lrt_stat)) {
    return(sprintf("Omnibus LRT (H0: all products equal): χ²(%d) = %s, %s.",
                   fit$lrt_df, dashboard_fmt_d(fit$lrt_stat), dashboard_fmt_p(fit$lrt_p)))
  }
  if (is.finite(fit$dependency_lrt_stat)) {
    return(sprintf("Equal vs. free thresholds LRT (assuming products differ): χ²(%d) = %s, %s.",
                   fit$dependency_lrt_df, dashboard_fmt_d(fit$dependency_lrt_stat),
                   dashboard_fmt_p(fit$dependency_lrt_p)))
  }
  fit$dependency_lrt_note %||% ""
}

dashboard_ranking_mle_export <- function(fit, mle, level, pairwise = FALSE) {
  keys <- if (pairwise) c("product_a", "product_b") else "product"
  source <- if (pairwise) "pairwise_summary" else "product_summary"
  bayes <- fit[[source]]
  if (is.null(mle)) {
    if (!is.null(bayes)) bayes$hdi_level <- level
    return(bayes)
  }
  out <- mle[[source]]
  fields <- setdiff(names(out), keys)
  names(out)[match(fields, names(out))] <- paste0("mle_", fields)
  out$mle_conf_level <- mle$conf_level
  if (is.null(bayes)) return(out)
  key <- if (pairwise) {
    function(x) paste0(nchar(x$product_a), ":", x$product_a, x$product_b)
  } else function(x) x$product
  bayes$hdi_level <- level
  cbind(bayes, out[match(key(bayes), key(out)), setdiff(names(out), keys), drop = FALSE])
}

dashboard_ranking_mle_product_table <- function(fit, mle, level) {
  tab <- dashboard_ranking_mle_export(fit, mle, level)
  label <- dashboard_fmt_level(level)
  ci <- mapply(dashboard_mle_interval, tab$mle_ci_low, tab$mle_ci_high)
  fmt <- function(x) vapply(x, dashboard_mle_fmt, character(1L))
  out <- data.frame(Product = tab$product, check.names = FALSE)
  if (is.null(fit)) {
    out[["MLE d′"]] <- fmt(tab$mle_estimate)
    out$SE <- fmt(tab$mle_se)
    out[[paste("MLE", label, "CI")]] <- ci
    out[["p-value"]] <- vapply(tab$mle_p_value, dashboard_mle_p, character(1L))
  } else {
    out[["Bayes d′"]] <- fmt(tab$mean)
    out[[paste("Bayes", label, "HDI")]] <- mapply(dashboard_mle_interval, tab$hdi_low, tab$hdi_high)
    out[["MLE d′"]] <- fmt(tab$mle_estimate)
    out[[paste("MLE", label, "CI")]] <- ci
    out[["Chance best"]] <- vapply(tab$prob_best, dashboard_fmt_pct, character(1L))
  }
  out
}

dashboard_ranking_mle_pairwise_table <- function(fit, mle, level) {
  tab <- dashboard_ranking_mle_export(fit, mle, level, pairwise = TRUE)
  out <- if (is.null(fit)) data.frame(Pair = paste(tab$product_a, "−", tab$product_b)) else
    dashboard_ranking_pairwise_table(fit, level)
  out[["MLE diff"]] <- vapply(tab$mle_estimate, dashboard_mle_fmt, character(1L))
  if (is.null(fit)) out$SE <- vapply(tab$mle_se, dashboard_mle_fmt, character(1L))
  out[[paste("MLE", dashboard_fmt_level(level), "CI")]] <- mapply(
    dashboard_mle_interval, tab$mle_ci_low, tab$mle_ci_high
  )
  out[["MLE p"]] <- vapply(tab$mle_p_value, dashboard_mle_p, character(1L))
  if (!mle$is_weighted_likelihood && "mle_p_similar" %in% names(tab)) {
    out[["MLE p (similar)"]] <- vapply(tab$mle_p_similar, dashboard_mle_p, character(1L))
  }
  out
}

dashboard_ranking_mle_threshold_table <- function(fit, mle, level) {
  source <- mle$r_summary %||% fit$r_summary
  names <- source$parameter[startsWith(source$parameter, "r_")]
  out <- data.frame(Threshold = names)
  fmt <- function(x) vapply(x, dashboard_mle_fmt, character(1L))
  label <- dashboard_fmt_level(level)
  if (!is.null(fit$r_summary)) {
    bayes <- fit$r_summary[match(names, fit$r_summary$parameter), ]
    mean_name <- if (is.null(mle$r_summary)) "Mean r" else "Bayes mean r"
    hdi_name <- if (is.null(mle$r_summary)) paste(label, "HDI") else paste("Bayes", label, "HDI")
    out[[mean_name]] <- fmt(bayes$mean)
    out[[hdi_name]] <- mapply(dashboard_mle_interval, bayes$hdi_low, bayes$hdi_high)
  }
  if (!is.null(mle$r_summary)) {
    tab <- mle$r_summary[match(names, mle$r_summary$parameter), ]
    out[["MLE r"]] <- fmt(tab$estimate)
    out[["MLE SE"]] <- fmt(tab$se)
    if (is.null(fit)) {
      out[[paste("MLE", label, "CI")]] <- mapply(dashboard_mle_interval, tab$ci_low, tab$ci_high)
    }
  }
  out
}

dashboard_plot_ranking_comparison <- function(fit, mle, level) {
  if (!mle$converged) return(dashboard_plot_ranking_forest(fit))
  standing <- mle$product_summary
  is_paired <- !is.null(fit)
  label <- dashboard_fmt_level(level)
  desc <- paste0("Frequentist MLE (", label, " CI)")
  info <- c(MLE = "#6e7781")
  types <- c(MLE = 2L)
  symbols <- c(MLE = 5L)
  legends <- c(MLE = desc)
  y <- seq_len(nrow(standing))
  products <- if (is_paired) fit$products else mle$products
  short <- dashboard_ranking_axis_labels(products)
  if (is_paired) {
    bayes <- fit$product_summary
    bayes <- bayes[order(bayes$mean, -seq_len(nrow(bayes))), ]
    standing <- standing[match(bayes$product, standing$product), ]
    y <- seq_len(nrow(bayes))
    labels <- short[match(bayes$product, products)]
    info <- c(Bayesian = dashboard_teal, info)
    types <- c(Bayesian = 1L, types)
    symbols <- c(Bayesian = 19L, symbols)
    legends <- c(Bayesian = paste0("Bayesian (", label, " HDI)"), legends)
  } else {
    standing <- standing[order(standing$estimate, -seq_len(nrow(standing))), ]
    labels <- short[match(standing$product, products)]
  }
  out <- data.frame(
    value = standing$estimate, lower = standing$ci_low, upper = standing$ci_high,
    position = y - if (is_paired) .14 else 0, model = "MLE"
  )
  if (is_paired) out <- rbind(data.frame(value = bayes$mean, lower = bayes$hdi_low,
    upper = bayes$hdi_high, position = y + .14, model = "Bayesian"), out)
  out$model <- factor(out$model, levels = names(info))
  if (dashboard_use_ggplot2()) {
    return(ggplot2::ggplot(out, ggplot2::aes(x = .data$value, y = .data$position,
                                           colour = .data$model)) +
      ggplot2::geom_vline(xintercept = 0, colour = dashboard_slate, linetype = "dashed") +
      ggplot2::geom_segment(ggplot2::aes(x = .data$lower, xend = .data$upper,
        yend = .data$position, linetype = .data$model), na.rm = TRUE) +
      ggplot2::geom_point(ggplot2::aes(shape = .data$model), size = 2.5, na.rm = TRUE) +
      ggplot2::scale_colour_manual(values = info, labels = legends, name = NULL) +
      ggplot2::scale_linetype_manual(values = types, labels = legends, name = NULL) +
      ggplot2::scale_shape_manual(values = symbols, labels = legends, name = NULL) +
      ggplot2::scale_y_continuous(breaks = y, labels = labels) +
      ggplot2::labs(x = "Product location (d′)", y = NULL) + dashboard_plot_theme() +
      ggplot2::theme(legend.position = "top") + ggplot2::guides(colour = ggplot2::guide_legend(ncol = 1)))
  }
  old <- graphics::par(mar = c(4, min(14, 2 + max(nchar(labels)) * .44), 3.2, 1))
  on.exit(graphics::par(old), add = TRUE)
  graphics::plot(out$value, out$position, type = "n", yaxt = "n", ylab = "",
                 xlab = "Product location (d′)", xlim = range(0, out$lower, out$upper, na.rm = TRUE))
  graphics::axis(2L, at = y, labels = labels, las = 1L, gap.axis = -1)
  graphics::abline(v = 0, col = dashboard_slate, lty = 2L)
  index <- as.character(out$model)
  graphics::segments(out$lower, out$position, out$upper, out$position,
                     col = info[index], lty = types[index])
  graphics::points(out$value, out$position, col = info[index], pch = symbols[index])
  graphics::legend(x = mean(graphics::par("usr")[1:2]),
                   y = graphics::grconvertY(.99, from = "nfc", to = "user"),
                   xjust = .5, yjust = 1, xpd = NA, bty = "n", legend = legends,
                   col = info, pch = symbols, lty = types, cex = .85)
  invisible(out)
}
