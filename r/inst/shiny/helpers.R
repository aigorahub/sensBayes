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
    "This result is worse than guessing. The standard interval collapses to zero, which looks like certainty. ",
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
  paste0("Not significant does not mean the products are the same. ",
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
    stop("Choose a valid criterion, sample-size range (1-500) and thresholds.")
  }
}

dashboard_assurance_at_n <- function(n, method, criterion, design_prior, analysis_prior,
                                     delta, prob_threshold, max_hdi_width, hdi_prob,
                                     hint = NULL) {
  dashboard_validate_assurance(criterion, n, n, delta, prob_threshold,
                               max_hdi_width, hdi_prob)
  bounds <- dashboard_design_bounds(design_prior)
  fit <- function(k) dashboard_without_protocol_warning(function() sensBayes::discrim_bayes(
    k, n, method = method, dprime_prior = analysis_prior, hdi_prob = hdi_prob))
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

dashboard_accent <- "#A34A38"
dashboard_accent_pale <- "#F1DDD7"
dashboard_slate <- "#6B7B72"
dashboard_muted <- "#566660"
dashboard_marker <- "#344840"
dashboard_ink <- "#1A2721"
dashboard_page <- "#F7F6F2"
dashboard_series_colours <- c(dashboard_accent, dashboard_slate, dashboard_ink,
                              "#B7862F", "#4D7290", "#8C5E7E")

dashboard_plot_theme <- function() {
  ggplot2::theme_minimal(base_size = 15) +
    ggplot2::theme(text = ggplot2::element_text(colour = dashboard_ink),
                   axis.text = ggplot2::element_text(colour = dashboard_muted),
                   panel.grid.major = ggplot2::element_line(colour = "#E4DFD3", linewidth = 0.4),
                   panel.grid.minor = ggplot2::element_blank(),
                   plot.background = ggplot2::element_rect(fill = dashboard_page, colour = NA),
                   legend.position = "bottom",
                   plot.caption = ggplot2::element_text(size = 12, colour = dashboard_muted))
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
                                         fill = dashboard_accent_pale)
    }
    figure <- figure + ggplot2::geom_line(colour = dashboard_accent, linewidth = 0.85)
    if (!is.null(prior)) {
      figure <- figure + ggplot2::geom_line(data = prior, colour = dashboard_slate,
                                           linetype = "dashed", linewidth = 0.7)
    }
    if (show_delta) {
      figure <- figure +
        ggplot2::geom_vline(xintercept = delta, colour = dashboard_marker, linetype = "dotted") +
        ggplot2::annotate("text", x = delta, y = ylim[2L] * 0.94, label = "matters",
                          colour = dashboard_marker, hjust = text_side, size = 4.3)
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
        hjust = 0, vjust = -0.7, colour = dashboard_muted, size = 4.3)
    }
    if (!is.null(prior)) figure <- figure + ggplot2::labs(caption = "Prior (dashed)")
    print(figure)
    return(invisible(figure))
  }
  graphics::plot(data$x, data$density, type = "n", xlim = xlim, ylim = ylim, xaxs = "i",
                 xlab = "d′", ylab = name, cex = 1)
  if (!is.null(band) && nrow(band) > 0L) {
    graphics::polygon(c(band$x[1L], band$x, tail(band$x, 1L)),
                      c(0, band$density, 0), col = dashboard_accent_pale, border = NA)
  }
  graphics::lines(data$x, data$density, col = dashboard_accent, lwd = 2)
  if (!is.null(prior)) {
    graphics::lines(prior$x, prior$density, col = dashboard_slate, lty = 2)
  }
  if (show_delta) {
    graphics::abline(v = delta, col = dashboard_marker, lty = 3)
    graphics::text(delta, ylim[2L] * 0.96, "matters", col = dashboard_marker,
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
                   adj = c(0, -0.7), col = dashboard_muted)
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
      ggplot2::geom_contour(colour = dashboard_accent,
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
                    col = dashboard_accent, drawlabels = FALSE)
  invisible(surface)
}

dashboard_plot_series <- function(data, x_label, y_label, target = NULL, upper = NULL) {
  groups <- split(data, data$series)
  colours <- stats::setNames(dashboard_series_colours[seq_along(groups)], names(groups))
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
        yintercept = target, linetype = "dotted", colour = dashboard_marker) +
        ggplot2::annotate("text", x = max(data$x), y = target, label = "target",
                          hjust = 1, vjust = -0.3, colour = dashboard_marker, size = 4.3) +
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
    graphics::abline(h = target, lty = 3, col = dashboard_marker)
    graphics::text(max(data$x), target, "target", adj = c(1, -0.35), col = dashboard_marker)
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
                            orientation = "y", width = 0.2, colour = dashboard_accent) +
      ggplot2::geom_point(colour = dashboard_accent) +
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
  graphics::segments(data$hdi_low, y, data$hdi_high, y, col = dashboard_accent)
  graphics::points(data$mean, y, pch = 19, col = dashboard_accent, xpd = TRUE)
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
  standard <- paste(deparse(value, width.cutoff = 80L, control = c("keepNA", "keepInteger")), collapse = "\n")
  if (is.double(value)) {
    parsed <- tryCatch(eval(parse(text = standard), envir = baseenv()), error = function(e) NULL)
    if (!identical(parsed, value)) {
      return(paste(deparse(value, width.cutoff = 80L, control = c("keepNA", "keepInteger", "digits17")), collapse = "\n"))
    }
  }
  standard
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
dashboard_protocol_warning <- function(message) {
  grepl("assume equal perceptual noise (Ennis, 2012)", message, fixed = TRUE)
}

dashboard_without_protocol_warning <- function(eval) {
  withCallingHandlers(eval(), warning = function(w) {
    if (dashboard_protocol_warning(conditionMessage(w))) invokeRestart("muffleWarning")
  })
}

dashboard_noise_items <- function(values) {
  if (length(unique(values)) > 1L) values[sort(names(values))] else NULL
}

dashboard_history_notice <- function(protocols, method, noise = NULL) {
  sources <- sort(unique(protocols))
  if (!length(sources) || identical(sources, method)) return("")
  label <- function(key) names(dashboard_protocols)[match(key, dashboard_protocols)]
  if (!is.null(noise)) {
    setting <- paste(sprintf("%s = %.2f", label(names(noise)), noise), collapse = ", ")
    return(sprintf(paste("Past tests are adjusted to the %s scale using your relative",
                         "perceptual noise settings (%s)."), label(method), setting))
  }
  sprintf(paste("Past tests use %s while the current test uses %s.",
                "Equal perceptual noise across protocols is assumed unless adjusted in Details."),
          paste(label(sources), collapse = ", "), label(method))
}

dashboard_planning_notice <- function(priors, method) {
  label <- function(key) names(dashboard_protocols)[match(key, dashboard_protocols)]
  adjusted <- character()
  unadjusted <- character()
  for (prior in priors) {
    if (!inherits(prior, "sensbayes_prior")) next
    sources <- sort(unique(prior$history_protocols))
    if (!length(sources) || identical(sources, method)) next
    if (isTRUE(prior$history_noise_calibrated)) {
      adjusted <- union(adjusted, sources)
    } else {
      unadjusted <- union(unadjusted, sources)
    }
  }
  parts <- character()
  if (length(adjusted)) {
    parts <- c(parts, sprintf(
      "Past tests use %s. They are adjusted to the %s scale using your noise settings in Priors and protocols.",
      paste(label(sort(adjusted)), collapse = ", "), label(method)
    ))
  }
  if (length(unadjusted)) {
    parts <- c(parts, sprintf(
      paste("Past tests use %s while the planned test uses %s.",
            "Equal perceptual noise is assumed. To change this, choose %s in Priors and protocols and set the noise in Details there."),
      paste(label(sort(unadjusted)), collapse = ", "), label(method), label(method)
    ))
  }
  paste(parts, collapse = " ")
}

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

dashboard_history_code <- function(studies, safeguard, correct, total, protocol, delta, level, noise = NULL) {
  input <- paste(capture.output(dput(studies)), collapse = "\n")
  calibration <- if (is.null(noise)) "" else {
    values <- vapply(unname(noise), dashboard_code_value, character(1L))
    items <- paste(names(noise), values, sep = " = ", collapse = ", ")
    paste0(", target_method = ", deparse(protocol), ", protocol_noise = c(", items, ")")
  }
  paste(
    "library(sensBayes)", paste0("studies <- ", input),
    sprintf("history <- prior_from_history(studies, robust_weight = %s%s)", safeguard, calibration),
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
        linetype = "dotted", color = dashboard_marker) +
        ggplot2::annotate("text", x = vertical, y = label_y, label = "matters", size = 4.3,
                          color = dashboard_marker, vjust = 0, hjust = if (vertical > mean(xlim)) 1 else 0)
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
    graphics::abline(h = horizontal, col = dashboard_marker, lty = 3, lwd = 2.2)
  }
  if (!is.null(vertical)) {
    graphics::segments(vertical, 0, vertical, ylim[2L], col = dashboard_marker, lty = 3, lwd = 2)
    graphics::text(vertical, ylim[2L], "matters", col = dashboard_marker,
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
  palette <- stats::setNames(c(dashboard_accent, dashboard_slate, dashboard_ink), plot_order)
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
    curves, c(Bayesian = dashboard_accent, Frequentist = dashboard_slate, target = dashboard_marker),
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
  tab$color <- ifelse(!centered & tab$product == fit$reference, dashboard_slate, dashboard_accent)
  if (dashboard_use_ggplot2()) {
    return(ggplot2::ggplot(tab, ggplot2::aes(.data$mean, .data$position)) +
      ggplot2::geom_vline(xintercept = 0, colour = dashboard_slate, linetype = "dashed") +
      ggplot2::geom_segment(ggplot2::aes(x = .data$hdi_low, xend = .data$hdi_high,
                                         yend = .data$position), colour = dashboard_accent) +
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
  graphics::segments(tab$hdi_low, tab$position, tab$hdi_high, tab$position, col = dashboard_accent)
  graphics::points(tab$mean, tab$position, col = tab$color, pch = 19L)
  invisible(tab)
}

dashboard_ranking_heatmap_colors <- function(values) {
  # The ramp stops at a mid terracotta so ink labels keep AA contrast on every tile.
  start <- c(239, 236, 228)
  end <- c(204, 125, 107)
  rgb <- round(outer(values, end - start) + matrix(start, nrow = length(values), ncol = 3L, byrow = TRUE))
  luminance <- function(rgb) {
    srgb <- rgb / 255
    linear <- ifelse(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055)^2.4)
    drop(linear %*% c(.2126, .7152, .0722))
  }
  light <- luminance(rgb)
  ink <- (light + .05) / (luminance(matrix(c(26, 39, 33), 1L)) + .05)
  paper <- (luminance(matrix(c(252, 251, 248), 1L)) + .05) / (light + .05)
  data.frame(fill = grDevices::rgb(rgb[,1], rgb[,2], rgb[,3], maxColorValue = 255),
             foreground = ifelse(ink >= paper, dashboard_ink, "#FCFBF8"),
             contrast = pmax(ink, paper))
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
      ggplot2::geom_tile(ggplot2::aes(fill = .data$fill), colour = dashboard_page, linewidth = 1.2) +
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
  info <- c(MLE = dashboard_slate)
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
    info <- c(Bayesian = dashboard_accent, info)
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

dashboard_ratings_csv_max_bytes <- 512000L
dashboard_ratings_sample <- "product,1,2,3,4,5\nRef,2,4,8,5,3\nTest,1,3,5,7,6\n"
dashboard_ratings_scales <- c(
  "Hedonic or intensity" = "standard",
  "Just-About-Right (JAR)" = "jar",
  "Relative to reference" = "relative"
)
dashboard_format_panel_preview <- function(data) {
  labels <- c(panelist_id = "Panelist", correct = "Correct", total = "Total",
              session_id = "Session", batch_id = "Batch", product_pair = "Product pair")
  ordered <- intersect(c("panelist_id", "correct", "total"), names(data))
  ordered <- c(ordered, setdiff(names(data), ordered))
  out <- data[, ordered, drop = FALSE]
  matched <- names(out) %in% names(labels)
  names(out)[matched] <- unname(labels[names(out)[matched]])
  out
}

dashboard_ratings_scale_names <- c(
  standard = "Hedonic or intensity",
  jar = "Just-About-Right (JAR)",
  relative = "Relative to reference"
)
dashboard_ratings_scale_short_names <- c(
  standard = "Hedonic or intensity",
  jar = "JAR",
  relative = "Relative"
)
dashboard_ratings_pooling_note <- paste(
  "Pooled MLE standard errors and p-values treat repeated ratings from the same",
  "subject as independent."
)
dashboard_ratings_aggregate_note <- paste(
  "Frequentist MLE applies to aggregate ratings models; uncheck",
  "'Fit subject scale-usage variation' to compare."
)
dashboard_ratings_jar_cats <- c(
  "Much too low", "Slightly too low", "Just about right",
  "Slightly too high", "Much too high"
)
dashboard_ratings_salt_cats <- c(
  "Much less salty", "Slightly less salty", "Same as reference",
  "Slightly more salty", "Much more salty"
)
dashboard_ratings_preset_scales <- c(
  "7-point hedonic (2 products)" = "standard",
  "9-point hedonic (4 products)" = "standard",
  "9-point sweetness intensity (3 products)" = "standard",
  "5-point JAR sweetness (single product)" = "jar",
  "5-point JAR sweetness (3 formulations)" = "jar",
  "5-point relative saltiness (3 products)" = "relative",
  "Panelist scale usage (hierarchical)" = "standard"
)

dashboard_hierarchical_ratings_preset_csv <- function() {
  shifts <- c(-1L, -1L, -1L, 0L, 0L, 0L, 0L, 0L, 1L, 1L, 1L, 1L)
  prods <- list(
    list("A", c(2L, 2L, 3L)),
    list("B", c(3L, 3L, 4L)),
    list("C", c(4L, 4L, 5L))
  )
  lines <- "subject_id,product,rating"
  for (idx in seq_along(shifts)) {
    sid <- sprintf("S%02d", idx)
    shift <- shifts[idx]
    for (entry in prods) {
      prod <- entry[[1L]]
      reps <- entry[[2L]]
      for (rep_idx in seq_along(reps) - 1L) {
        val <- min(5L, max(1L, reps[rep_idx + 1L] + shift + ((idx + rep_idx) %% 3L - 1L) %/% 2L))
        lines <- c(lines, sprintf("%s,%s,%d", sid, prod, val))
      }
    }
  }
  paste0(paste(lines, collapse = "\n"), "\n")
}

dashboard_wide_ratings_data <- function(products, categories, counts) {
  mat <- matrix(as.integer(counts), nrow = length(products), ncol = length(categories), byrow = TRUE)
  list(
    format = "wide",
    products = as.character(products),
    categories = as.character(categories),
    n_categories = length(categories),
    counts = mat,
    frame = NULL,
    subjects = character(),
    effective_trials = sum(as.double(mat)),
    active_matrix = matrix(as.double(mat), nrow = nrow(mat), ncol = ncol(mat))
  )
}

dashboard_ratings_presets <- function() {
  list(
    "7-point hedonic (2 products)" = dashboard_wide_ratings_data(
      c("Ref", "Test"), as.character(1:7),
      c(2L, 4L, 3L, 5L, 8L, 5L, 7L,
        4L, 5L, 3L, 2L, 3L, 1L, 3L)
    ),
    "9-point hedonic (4 products)" = dashboard_wide_ratings_data(
      c("Control", "Blend A", "Blend B", "Blend C"), as.character(1:9),
      c(1L, 2L, 4L, 6L, 10L, 12L, 8L, 5L, 2L,
        0L, 1L, 2L, 4L, 7L, 11L, 13L, 8L, 4L,
        0L, 1L, 2L, 3L, 6L, 10L, 14L, 9L, 5L,
        3L, 6L, 8L, 10L, 9L, 7L, 4L, 2L, 1L)
    ),
    "9-point sweetness intensity (3 products)" = dashboard_wide_ratings_data(
      c("2% sucrose", "5% sucrose", "8% sucrose"), as.character(1:9),
      c(6L, 10L, 9L, 7L, 4L, 2L, 1L, 1L, 0L,
        1L, 2L, 5L, 8L, 10L, 7L, 4L, 2L, 1L,
        0L, 0L, 1L, 2L, 4L, 8L, 11L, 9L, 5L)
    ),
    "5-point JAR sweetness (single product)" = dashboard_wide_ratings_data(
      "Product 1", dashboard_ratings_jar_cats,
      c(10L, 15L, 20L, 25L, 18L)
    ),
    "5-point JAR sweetness (3 formulations)" = dashboard_wide_ratings_data(
      c("Low Sugar", "Target", "High Sugar"), dashboard_ratings_jar_cats,
      c(18L, 22L, 16L, 4L, 0L,
        3L, 12L, 30L, 12L, 3L,
        1L, 5L, 15L, 24L, 15L)
    ),
    "5-point relative saltiness (3 products)" = dashboard_wide_ratings_data(
      c("30% less salt", "15% less salt", "Sea salt blend"), dashboard_ratings_salt_cats,
      c(14L, 19L, 12L, 4L, 1L,
        4L, 12L, 24L, 8L, 2L,
        2L, 6L, 22L, 14L, 6L)
    ),
    "Panelist scale usage (hierarchical)" = dashboard_parse_ratings_csv(
      dashboard_hierarchical_ratings_preset_csv(),
      scale_type = "standard",
      n_categories = 5L
    )
  )
}

dashboard_ratings_csv_rows <- function(text) {
  tokens <- dashboard_csv_tokens(text)
  rows <- vector("list", 2001L)
  n <- 0L
  line <- 1L
  row_start <- 1L
  row <- character()
  field <- NULL
  save_row <- function() {
    n <<- n + 1L
    if (n > length(rows)) stop("Ratings CSV must have at most 2,000 rows.", call. = FALSE)
    cells <- if (length(row) || !is.null(field)) c(row, if (is.null(field)) "" else field) else character()
    rows[[n]] <<- list(line = row_start, cells = cells)
  }
  for (token in tokens) {
    if (token == ",") {
      row <- c(row, if (is.null(field)) "" else field)
      if (length(row) > 64L) stop("Ratings CSV has too many columns.", call. = FALSE)
      field <- NULL
    } else if (token %in% c("\r", "\n", "\r\n")) {
      if (n == 0L || length(row) || !is.null(field)) save_row()
      row <- character()
      field <- NULL
      line <- line + 1L
      row_start <- line
    } else {
      if (!is.null(field) || token == '"') {
        stop("Ratings CSV contains an unescaped or misplaced quote.", call. = FALSE)
      }
      field <- if (startsWith(token, '"')) {
        gsub('""', '"', substr(token, 2L, nchar(token) - 1L), fixed = TRUE)
      } else token
      if (nchar(field) > 131072L) {
        stop("Ratings CSV fields must be at most 131,072 characters.", call. = FALSE)
      }
      if (grepl("\n", field, fixed = TRUE)) {
        line <- line + lengths(regmatches(field, gregexpr("\n", field, fixed = TRUE)))
      }
    }
  }
  if (length(row) || !is.null(field)) save_row()
  rows[seq_len(n)]
}

dashboard_ratings_strip <- function(x) {
  trimws(x, whitespace =
    "[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]")
}

dashboard_is_long_ratings_csv <- function(text) {
  if (is.null(text) || (!is.raw(text) && (!is.character(text) || length(text) != 1L || is.na(text)))) {
    return(FALSE)
  }
  raw <- if (is.raw(text)) text else charToRaw(enc2utf8(text))
  if (!length(raw) || length(raw) > dashboard_ratings_csv_max_bytes || any(raw == as.raw(0))) {
    return(FALSE)
  }
  decoded <- rawToChar(raw)
  Encoding(decoded) <- "UTF-8"
  if (is.na(iconv(decoded, from = "UTF-8", to = "UTF-8"))) return(FALSE)
  decoded <- sub("^\ufeff", "", decoded)
  rows <- tryCatch(dashboard_ratings_csv_rows(decoded), error = function(e) NULL)
  if (is.null(rows) || !length(rows)) return(FALSE)
  any(dashboard_ratings_strip(rows[[1L]]$cells) == "rating")
}

dashboard_ratings_parse_int <- function(text, line, label) {
  if (grepl("[\r\n]", text)) {
    stop(sprintf("Line %d, %s: enter a single-line whole number.", line, label), call. = FALSE)
  }
  trimmed <- dashboard_ratings_strip(text)
  digits <- sub("^0+", "", trimmed)
  if (!grepl("^[0-9]+$", trimmed) || nchar(digits) > 10L) {
    stop(sprintf("Line %d, %s: enter a nonnegative whole number.", line, label), call. = FALSE)
  }
  val <- as.numeric(if (nzchar(digits)) digits else "0")
  if (!is.finite(val) || val > .Machine$integer.max) {
    stop(sprintf("Line %d, %s: value exceeds integer limit.", line, label), call. = FALSE)
  }
  as.integer(val)
}

dashboard_ratings_parse_weight <- function(text, line) {
  if (grepl("[\r\n]", text)) {
    stop(sprintf("Line %d, weight: enter a finite nonnegative weight on one line.", line), call. = FALSE)
  }
  trimmed <- dashboard_ratings_strip(text)
  decimal <- "^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][+-]?[0-9]+)?$"
  if (!grepl(decimal, trimmed)) {
    stop(sprintf("Line %d, weight: enter a finite nonnegative weight.", line), call. = FALSE)
  }
  val <- as.numeric(trimmed)
  mantissa <- sub("[eE].*$", "", trimmed)
  if (!is.finite(val) || val < 0 || (val == 0 && grepl("[1-9]", mantissa))) {
    stop(sprintf("Line %d, weight: enter a finite nonnegative weight.", line), call. = FALSE)
  }
  val
}

dashboard_parse_ratings_csv <- function(text, scale_type = "standard", n_categories = NULL) {
  if (!is.character(scale_type) || length(scale_type) != 1L ||
      !scale_type %in% c("standard", "jar", "relative")) {
    stop("Choose a valid rating scale type.", call. = FALSE)
  }
  if (!is.null(n_categories)) {
    if (!is.numeric(n_categories) || is.logical(n_categories) || length(n_categories) != 1L ||
        !is.finite(n_categories) || n_categories != floor(n_categories) ||
        n_categories < 2 || n_categories > 11) {
      stop("Scale points (K) must be a whole number from 2 to 11.", call. = FALSE)
    }
    n_categories <- as.integer(n_categories)
  }
  if (!is.raw(text) && (!is.character(text) || length(text) != 1L || is.na(text))) {
    stop("Ratings CSV must be valid UTF-8 CSV.", call. = FALSE)
  }
  raw <- if (is.raw(text)) text else charToRaw(enc2utf8(text))
  if (length(raw) > dashboard_ratings_csv_max_bytes) {
    stop("Ratings CSV must be at most 500 KB.", call. = FALSE)
  }
  if (any(raw == as.raw(0))) {
    stop("Ratings CSV must not contain NUL bytes.", call. = FALSE)
  }
  decoded <- rawToChar(raw)
  Encoding(decoded) <- "UTF-8"
  if (is.na(iconv(decoded, from = "UTF-8", to = "UTF-8"))) {
    stop("Ratings CSV must be valid UTF-8 CSV.", call. = FALSE)
  }
  decoded <- sub("^\ufeff", "", decoded)
  records <- dashboard_ratings_csv_rows(decoded)
  if (!length(records) || !length(records[[1L]]$cells) ||
      (length(records[[1L]]$cells) == 1L && !nzchar(records[[1L]]$cells[1L]))) {
    stop("Line 1: enter a ratings CSV header and at least one row.", call. = FALSE)
  }
  raw_header <- records[[1L]]$cells
  if (any(grepl("[\r\n]", raw_header))) {
    stop("Line 1: column headers must be nonblank single-line names.", call. = FALSE)
  }
  header <- dashboard_ratings_strip(raw_header)
  if (any(!nzchar(header))) {
    stop("Line 1: column headers must be nonblank single-line names.", call. = FALSE)
  }
  if (anyDuplicated(header)) {
    stop("Line 1: duplicate column headers are not allowed.", call. = FALSE)
  }
  data_rows <- Filter(function(entry) {
    cells <- entry$cells
    length(cells) > 0L && !(length(cells) == 1L && !nzchar(cells[1L]))
  }, records[-1L])
  if (!length(data_rows)) stop("Enter at least one ratings row.", call. = FALSE)
  if (length(data_rows) > 2000L) stop("Ratings CSV must have at most 2,000 rows.", call. = FALSE)

  is_relative <- scale_type %in% c("jar", "relative")

  if ("rating" %in% header) {
    allowed <- c("product", "rating", "count", "weight", "subject_id")
    if (!"product" %in% header || length(setdiff(header, allowed)) > 0L) {
      stop("Line 1: long ratings CSV must use product, rating, and optional count, weight, subject_id columns.",
           call. = FALSE)
    }
    p_idx <- match("product", header)
    r_idx <- match("rating", header)
    c_idx <- match("count", header, nomatch = 0L)
    w_idx <- match("weight", header, nomatch = 0L)
    s_idx <- match("subject_id", header, nomatch = 0L)

    n_rows <- length(data_rows)
    prods <- character(n_rows)
    rats <- integer(n_rows)
    cnts <- integer(n_rows)
    wts <- numeric(n_rows)
    sids <- character(n_rows)
    keep <- logical(n_rows)
    total_mass <- 0

    for (i in seq_len(n_rows)) {
      entry <- data_rows[[i]]
      line <- entry$line
      cells <- entry$cells
      if (length(cells) != length(header)) {
        stop(sprintf("Line %d: the column count differs from the headers.", line), call. = FALSE)
      }
      raw_prod <- cells[p_idx]
      prod <- dashboard_ratings_strip(raw_prod)
      if (grepl("[\r\n]", raw_prod) || !nzchar(prod)) {
        stop(sprintf("Line %d, product: enter a product name on one line.", line), call. = FALSE)
      }
      r_val <- dashboard_ratings_parse_int(cells[r_idx], line, "rating")
      if (r_val < 1L || r_val > 11L) {
        stop(sprintf("Line %d, rating: enter a whole category number from 1 to 11.", line), call. = FALSE)
      }
      cnt <- if (c_idx > 0L) dashboard_ratings_parse_int(cells[c_idx], line, "count") else 1L
      wt <- if (w_idx > 0L) dashboard_ratings_parse_weight(cells[w_idx], line) else 1
      sid <- ""
      if (s_idx > 0L) {
        raw_sid <- cells[s_idx]
        sid <- dashboard_ratings_strip(raw_sid)
        if (grepl("[\r\n]", raw_sid) || !nzchar(sid)) {
          stop(sprintf("Line %d, subject_id: enter a subject ID on one line.", line), call. = FALSE)
        }
      }
      mass <- as.double(cnt) * wt
      if (!is.finite(mass)) stop(sprintf("Line %d: effective weight overflows.", line), call. = FALSE)
      if (mass > 0) {
        keep[i] <- TRUE
        prods[i] <- prod
        rats[i] <- r_val
        cnts[i] <- cnt
        wts[i] <- wt
        sids[i] <- sid
        total_mass <- total_mass + mass
      }
    }
    if (!any(keep) || !is.finite(total_mass) || total_mass <= 0 || total_mass > 1e15) {
      stop("Ratings require positive effective weight up to 1e15.", call. = FALSE)
    }
    prods <- prods[keep]
    rats <- rats[keep]
    cnts <- cnts[keep]
    wts <- wts[keep]
    sids <- if (s_idx > 0L) sids[keep] else character()

    products_order <- unique(prods)
    subjects_order <- if (s_idx > 0L) unique(sids) else character()
    if (length(products_order) > 12L) stop("Use at most 12 rated products.", call. = FALSE)
    if (length(subjects_order) > 200L) stop("Use at most 200 distinct subjects.", call. = FALSE)

    max_rating <- max(rats)
    if (is_relative) {
      if (is.null(n_categories)) {
        stop("Set Scale points (K) explicitly to an odd integer (3 to 11) for long JAR or relative ratings.",
             call. = FALSE)
      }
      k <- n_categories
    } else {
      k <- if (is.null(n_categories)) max_rating else n_categories
    }
    if (k < 2L || k > 11L) stop("Use between 2 and 11 ordered categories.", call. = FALSE)
    if (is_relative && (k < 3L || k %% 2L == 0L)) {
      stop("JAR and relative scales require an odd number of categories (3 to 11).", call. = FALSE)
    }
    if (max_rating > k) {
      stop(sprintf("Observed rating %d exceeds the selected %d-point scale.", max_rating, k), call. = FALSE)
    }
    if (!is_relative && length(products_order) < 2L) {
      stop("Hedonic or intensity ratings need at least 2 products.", call. = FALSE)
    }

    df <- data.frame(product = prods, rating = rats, stringsAsFactors = FALSE)
    if (c_idx > 0L) df$count <- cnts
    if (w_idx > 0L) df$weight <- wts
    if (s_idx > 0L) df$subject_id <- sids

    active_mat <- matrix(0, nrow = length(products_order), ncol = k)
    p_map <- match(prods, products_order)
    for (j in seq_along(prods)) {
      active_mat[p_map[j], rats[j]] <- active_mat[p_map[j], rats[j]] + as.double(cnts[j]) * wts[j]
    }
    return(list(
      format = "long",
      products = products_order,
      categories = as.character(seq_len(k)),
      n_categories = as.integer(k),
      counts = NULL,
      frame = df,
      subjects = subjects_order,
      effective_trials = total_mass,
      active_matrix = active_mat
    ))
  }

  if (length(header) < 3L || !identical(header[1L], "product")) {
    stop("Line 1: use product,<cat1>,<cat2>,... for wide counts or product,rating[,count,weight,subject_id] for long data.",
         call. = FALSE)
  }
  cat_labels <- header[-1L]
  k <- length(cat_labels)
  if (k < 2L || k > 11L) {
    stop("Wide ratings tables must have 2 to 11 category columns.", call. = FALSE)
  }
  if (!is.null(n_categories) && !identical(n_categories, k)) {
    stop(sprintf("Wide table has %d category columns, which does not match n_categories=%d.", k, n_categories),
         call. = FALSE)
  }
  if (is_relative && (k < 3L || k %% 2L == 0L)) {
    stop("JAR and relative scales require an odd number of category columns (3 to 11).", call. = FALSE)
  }
  if (length(data_rows) > 12L) stop("Use at most 12 rated products.", call. = FALSE)

  n_rows <- length(data_rows)
  products_order <- character(n_rows)
  counts_mat <- matrix(0L, nrow = n_rows, ncol = k)
  total_count <- 0

  for (i in seq_len(n_rows)) {
    entry <- data_rows[[i]]
    line <- entry$line
    cells <- entry$cells
    if (length(cells) != length(header)) {
      stop(sprintf("Line %d: the column count differs from the headers.", line), call. = FALSE)
    }
    raw_prod <- cells[1L]
    prod <- dashboard_ratings_strip(raw_prod)
    if (grepl("[\r\n]", raw_prod) || !nzchar(prod)) {
      stop(sprintf("Line %d, product: enter a product name on one line.", line), call. = FALSE)
    }
    if (prod %in% products_order[seq_len(i - 1L)]) {
      stop(sprintf("Line %d, product: duplicate product '%s' in wide count table.", line, prod), call. = FALSE)
    }
    products_order[i] <- prod
    row_vals <- integer(k)
    for (c in seq_len(k)) {
      row_vals[c] <- dashboard_ratings_parse_int(cells[c + 1L], line, cat_labels[c])
    }
    row_sum <- sum(as.double(row_vals))
    if (row_sum <= 0) {
      stop(sprintf("Line %d, product: '%s' must have at least one observation.", line, prod), call. = FALSE)
    }
    counts_mat[i, ] <- row_vals
    total_count <- total_count + row_sum
  }
  if (!is.finite(total_count) || total_count <= 0 || total_count > 1e15) {
    stop("Ratings require positive total observations up to 1e15.", call. = FALSE)
  }
  if (!is_relative && length(products_order) < 2L) {
    stop("Hedonic or intensity ratings need at least 2 products.", call. = FALSE)
  }
  list(
    format = "wide",
    products = products_order,
    categories = cat_labels,
    n_categories = as.integer(k),
    counts = counts_mat,
    frame = NULL,
    subjects = character(),
    effective_trials = total_count,
    active_matrix = matrix(as.double(counts_mat), nrow = n_rows, ncol = k)
  )
}

dashboard_validate_ratings_scale <- function(data, scale_type) {
  if (!is.character(scale_type) || length(scale_type) != 1L ||
      !scale_type %in% c("standard", "jar", "relative")) {
    stop("Choose a valid rating scale type.", call. = FALSE)
  }
  is_relative <- scale_type %in% c("jar", "relative")
  if (is_relative && (data$n_categories < 3L || data$n_categories %% 2L == 0L)) {
    stop("JAR and relative scales require an odd number of categories (3 to 11).", call. = FALSE)
  }
  if (!is_relative && length(data$products) < 2L) {
    stop("Hedonic or intensity ratings need at least 2 products.", call. = FALSE)
  }
  invisible(TRUE)
}

dashboard_ratings_reference_choices <- function(products) {
  dashboard_ranking_reference_choices(products)
}

dashboard_format_ratings_reference <- function(reference, scale_type, products) {
  if (identical(scale_type, "jar")) return("Ideal at d′ = 0")
  if (identical(scale_type, "relative")) return("Reference at d′ = 0")
  if (identical(as.character(reference), "mean") && !"mean" %in% as.character(products)) {
    return("Mean (zero-sum)")
  }
  as.character(reference)
}

dashboard_ratings_options <- function(scale_type = "standard", reference_key = "item:0",
                                      prior_sd = 2.5, tau_sd = 2.0, delta = 0.5,
                                      level = 0.95, hierarchical = FALSE, sigma = 0.5) {
  list(
    scale_type = scale_type, reference_key = reference_key,
    prior_sd = prior_sd, tau_sd = tau_sd, delta = delta,
    level = level, hierarchical = hierarchical, sigma = sigma
  )
}

dashboard_ratings_resolve_reference <- function(data, options) {
  if (options$scale_type %in% c("jar", "relative")) {
    return(list(products = data$products, counts = data$counts, reference = NULL))
  }
  choices <- dashboard_ratings_reference_choices(data$products)
  if (!options$reference_key %in% names(choices)) {
    stop("Choose a reference from the current products.", call. = FALSE)
  }
  if (identical(options$reference_key, "center:mean")) {
    return(list(products = data$products, counts = data$counts, reference = "mean"))
  }
  chosen <- unname(choices[options$reference_key])
  if (identical(chosen, "mean")) {
    order_idx <- c(which(data$products == "mean"), which(data$products != "mean"))
    counts <- if (!is.null(data$counts)) data$counts[order_idx, , drop = FALSE] else NULL
    return(list(products = data$products[order_idx], counts = counts, reference = NULL))
  }
  ref <- if (identical(options$reference_key, "item:0")) NULL else chosen
  list(products = data$products, counts = data$counts, reference = ref)
}

dashboard_ratings_mle_arguments <- function(data, options) {
  dashboard_validate_ratings_scale(data, options$scale_type)
  if (!is.numeric(options$delta) || length(options$delta) != 1L ||
      !is.finite(options$delta) || options$delta <= 0) {
    stop("Smallest d′ that matters must be positive and finite.", call. = FALSE)
  }
  if (!is.numeric(options$level) || length(options$level) != 1L ||
      !is.finite(options$level) || options$level < 0.5 || options$level > 0.99) {
    stop("Interval level must lie between 50 and 99 percent.", call. = FALSE)
  }
  resolved <- dashboard_ratings_resolve_reference(data, options)
  args <- list()
  if (identical(data$format, "wide")) {
    args$counts <- if (nrow(resolved$counts) == 1L) as.integer(resolved$counts[1L, ]) else resolved$counts
    args$products <- resolved$products
    args$categories <- data$categories
  } else {
    args$data <- data$frame
    args$products <- resolved$products
    args$n_categories <- data$n_categories
  }
  args$scale_type <- options$scale_type
  if (!is.null(resolved$reference)) args$reference <- resolved$reference
  args$delta <- options$delta
  args$conf_level <- options$level
  args
}

dashboard_ratings_arguments <- function(data, options) {
  positive <- function(x, name) {
    if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x <= 0) {
      stop(name, " must be positive and finite.", call. = FALSE)
    }
  }
  positive(options$prior_sd, "Location prior SD")
  positive(options$tau_sd, "Boundary prior SD")
  if (isTRUE(options$hierarchical)) {
    positive(options$sigma, "Subject SD prior scale")
    if (!identical(data$format, "long") || length(data$subjects) < 2L) {
      stop("Subject scale-usage variation requires long CSV data with at least two active subjects.",
           call. = FALSE)
    }
  }
  args <- dashboard_ratings_mle_arguments(data, options)
  args$hdi_prob <- args$conf_level
  args$conf_level <- NULL
  loc_prior <- sensBayes::prior_normal(0, options$prior_sd)
  tau_prior <- if (options$scale_type %in% c("jar", "relative")) {
    sensBayes::prior_half_normal(options$tau_sd)
  } else {
    sensBayes::prior_normal(0, options$tau_sd)
  }
  if (isTRUE(options$hierarchical)) {
    args$counts <- NULL
    args$mu_prior <- loc_prior
    args$tau_prior <- tau_prior
    args$sigma_prior <- sensBayes::prior_half_normal(options$sigma)
  } else {
    args$dprime_prior <- loc_prior
    args$tau_prior <- tau_prior
  }
  args
}

dashboard_ratings_mle_key <- function(data, options) {
  list(data = data, options = options[c("scale_type", "reference_key", "delta", "level")])
}

dashboard_fit_ratings_mle <- function(data, options) {
  do.call(sensBayes::ratings_mle, dashboard_ratings_mle_arguments(data, options))
}

dashboard_fit_ratings <- function(data, options, sampling) {
  runner <- if (isTRUE(options$hierarchical)) {
    sensBayes::hierarchical_ratings_bayes
  } else {
    sensBayes::ratings_bayes
  }
  do.call(runner, c(dashboard_ratings_arguments(data, options), sampling))
}

dashboard_clamp_zero <- function(x) {
  if (!is.numeric(x)) return(x)
  out <- as.double(x)
  zero <- is.finite(out) & abs(out) < 1e-12
  out[zero] <- 0.0
  out
}

dashboard_ratings_fmt <- function(value) {
  val <- dashboard_clamp_zero(value)
  if (is.finite(val)) dashboard_fmt_d(val) else "—"
}

dashboard_ratings_interval <- function(low, high) {
  lo <- dashboard_clamp_zero(low)
  hi <- dashboard_clamp_zero(high)
  if (all(is.finite(c(lo, hi)))) dashboard_fmt_interval(lo, hi) else "—"
}

dashboard_ratings_pct <- function(value) {
  if (is.finite(value)) dashboard_fmt_pct(value) else "—"
}

dashboard_ratings_takeaway <- function(fit) {
  sensBayes::interpret(fit)
}

dashboard_ratings_mle_caption <- function(fit) {
  if (is.null(fit) || !isTRUE(fit$converged)) return("")
  if (isTRUE(fit$is_weighted_likelihood)) {
    return(paste("Weighted ratings use a pseudo-likelihood.",
                 "The standard errors and intervals are model-based."))
  }
  if (!is.null(fit$lrt_stat) && is.finite(fit$lrt_stat) &&
      !is.null(fit$lrt_p) && is.finite(fit$lrt_p)) {
    null_desc <- if (identical(fit$scale_type, "jar")) {
      "all products matching ideal"
    } else if (identical(fit$scale_type, "relative")) {
      "all products matching reference"
    } else {
      "equal product locations"
    }
    return(sprintf("Omnibus LRT (H0: %s): χ²(%d) = %s, %s.",
                   null_desc, as.integer(fit$lrt_df),
                   dashboard_fmt_d(fit$lrt_stat), dashboard_fmt_p(fit$lrt_p)))
  }
  ""
}

dashboard_ratings_preview <- function(data) {
  mat <- data$active_matrix
  fmt_col <- function(j) {
    vapply(mat[, j], function(v) {
      if (v == 0) {
        "0"
      } else if (v == trunc(v)) {
        sprintf("%.0f", v)
      } else if (abs(v) < 1e-4) {
        sprintf("%.4g", v)
      } else {
        sub("\\.?0+$", "", sprintf("%.4f", round(v, 4L)))
      }
    }, character(1L))
  }
  cols <- c(list(as.character(data$products)), lapply(seq_len(ncol(mat)), fmt_col))
  out <- as.data.frame(cols, stringsAsFactors = FALSE, check.names = FALSE)
  names(out) <- c("Product", as.character(data$categories))
  out
}

dashboard_ratings_superiority_matrix <- function(fit) {
  products <- as.character(fit$products)
  n_prod <- length(products)
  if (n_prod < 2L) return(NULL)
  mat <- matrix(NA_real_, nrow = n_prod, ncol = n_prod, dimnames = list(products, products))
  diag(mat) <- 0.5
  pairs <- fit$pairwise_summary
  # JAR/relative pairwise_summary begins with P baseline rows; skip them so
  # products named "Ideal" or "Ideal (0)" cannot corrupt the 0.5 diagonal.
  if (fit$scale_type %in% c("jar", "relative")) {
    if (nrow(pairs) <= n_prod) return(mat)
    pairs <- pairs[seq.int(n_prod + 1L, nrow(pairs)), , drop = FALSE]
  }
  for (r in seq_len(nrow(pairs))) {
    i <- match(as.character(pairs$product_a[r]), products)
    j <- match(as.character(pairs$product_b[r]), products)
    if (!is.na(i) && !is.na(j)) {
      p <- min(1, max(0, as.double(pairs$prob_greater[r])))
      q <- min(1, max(0, 1 - p))
      mat[i, j] <- if (p == 0) 0 else p
      mat[j, i] <- if (q == 0) 0 else q
    }
  }
  mat
}

dashboard_clean_mle_df <- function(df) {
  if ("estimate" %in% names(df)) df$estimate <- dashboard_clamp_zero(df$estimate)
  df
}

dashboard_ratings_product_export <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  if (is.null(fit)) {
    raw <- dashboard_clean_mle_df(use_mle$product_summary)
    fields <- setdiff(names(raw), c("product", "rating_mean"))
    names(raw)[match(fields, names(raw))] <- paste0("mle_", fields)
    raw$mle_conf_level <- use_mle$conf_level
    return(raw)
  }
  base <- fit$product_summary
  base$hdi_level <- level
  if (is.null(use_mle)) return(base)
  freq <- dashboard_clean_mle_df(use_mle$product_summary)
  freq$rating_mean <- NULL
  fields <- setdiff(names(freq), "product")
  names(freq)[match(fields, names(freq))] <- paste0("mle_", fields)
  freq$mle_conf_level <- use_mle$conf_level
  idx <- match(as.character(base$product), as.character(freq$product))
  cbind(base, freq[idx, setdiff(names(freq), "product"), drop = FALSE])
}

dashboard_ratings_product_table <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  tab <- dashboard_ratings_product_export(fit, use_mle, level)
  main <- fit %||% use_mle
  lvl <- dashboard_fmt_level(level)
  is_jar <- identical(main$scale_type, "jar")
  multi <- length(main$products) >= 2L
  fmt <- function(x) vapply(x, dashboard_ratings_fmt, character(1L))
  out <- data.frame(
    Product = as.character(tab$product),
    "Raw mean" = fmt(tab$rating_mean),
    check.names = FALSE, stringsAsFactors = FALSE
  )
  if (is.null(fit)) {
    out[["MLE d′"]] <- fmt(tab$mle_estimate)
    out$SE <- fmt(tab$mle_se)
    out[[paste("MLE", lvl, "CI")]] <- mapply(dashboard_ratings_interval, tab$mle_ci_low, tab$mle_ci_high)
    out[["p-value"]] <- vapply(tab$mle_p_value, dashboard_mle_p, character(1L))
  } else {
    mean_col <- if (!is.null(use_mle)) "Bayes d′" else "Mean d′"
    hdi_col <- if (!is.null(use_mle)) paste("Bayes", lvl, "HDI") else paste(lvl, "HDI")
    out[[mean_col]] <- fmt(tab$mean)
    if (is.null(use_mle)) out$SD <- fmt(tab$sd)
    out[[hdi_col]] <- mapply(dashboard_ratings_interval, tab$hdi_low, tab$hdi_high)
    if (!is.null(use_mle)) {
      out[["MLE d′"]] <- fmt(tab$mle_estimate)
      out[[paste("MLE", lvl, "CI")]] <- mapply(dashboard_ratings_interval, tab$mle_ci_low, tab$mle_ci_high)
    }
    if (multi) {
      best_col <- if (is_jar) "Closest to ideal" else "Chance highest"
      out[[best_col]] <- vapply(tab$prob_best, dashboard_ratings_pct, character(1L))
    }
  }
  out
}

dashboard_ratings_pairwise_export <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  main <- fit %||% use_mle
  baseline_count <- if (main$scale_type %in% c("jar", "relative")) length(main$products) else 0L
  make_key <- function(df) {
    a <- as.character(df$product_a)
    b <- as.character(df$product_b)
    base_flag <- ifelse(seq_len(nrow(df)) <= baseline_count, "1:", "0:")
    paste0(base_flag, nchar(a), ":", a, "\r", b)
  }
  if (is.null(fit)) {
    raw <- dashboard_clean_mle_df(use_mle$pairwise_summary)
    fields <- setdiff(names(raw), c("product_a", "product_b"))
    names(raw)[match(fields, names(raw))] <- paste0("mle_", fields)
    raw$mle_conf_level <- use_mle$conf_level
    return(raw)
  }
  base <- fit$pairwise_summary
  base$hdi_level <- level
  if (is.null(use_mle)) return(base)
  freq <- dashboard_clean_mle_df(use_mle$pairwise_summary)
  freq_keys <- make_key(freq)
  base_keys <- make_key(base)
  fields <- setdiff(names(freq), c("product_a", "product_b"))
  names(freq)[match(fields, names(freq))] <- paste0("mle_", fields)
  freq$mle_conf_level <- use_mle$conf_level
  idx <- match(base_keys, freq_keys)
  cbind(base, freq[idx, setdiff(names(freq), c("product_a", "product_b")), drop = FALSE])
}

dashboard_ratings_pairwise_table <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  tab <- dashboard_ratings_pairwise_export(fit, use_mle, level)
  if (!nrow(tab)) return(data.frame())
  lvl <- dashboard_fmt_level(level)
  fmt <- function(x) vapply(x, dashboard_ratings_fmt, character(1L))
  pct <- function(x) vapply(x, dashboard_ratings_pct, character(1L))
  out <- data.frame(
    Pair = paste(tab$product_a, "−", tab$product_b),
    check.names = FALSE, stringsAsFactors = FALSE
  )
  if (!is.null(fit)) {
    out[[if (!is.null(use_mle)) "Bayes diff" else "Mean d′"]] <- fmt(tab$mean)
    out[[if (!is.null(use_mle)) paste("Bayes", lvl, "HDI") else paste(lvl, "HDI")]] <- mapply(
      dashboard_ratings_interval, tab$hdi_low, tab$hdi_high
    )
    out[["Chance A > B"]] <- pct(tab$prob_greater)
    if ("prob_different" %in% names(tab)) out[["Chance |d′| > δ"]] <- pct(tab$prob_different)
    if (is.null(use_mle) && "prob_similar" %in% names(tab)) {
      out[["Chance |d′| ≤ δ"]] <- pct(tab$prob_similar)
    }
  }
  if (!is.null(use_mle)) {
    out[["MLE diff"]] <- fmt(tab$mle_estimate)
    if (is.null(fit)) out$SE <- fmt(tab$mle_se)
    out[[paste("MLE", lvl, "CI")]] <- mapply(dashboard_ratings_interval, tab$mle_ci_low, tab$mle_ci_high)
    out[["MLE p"]] <- vapply(tab$mle_p_value, dashboard_mle_p, character(1L))
    if (!isTRUE(use_mle$is_weighted_likelihood) && "mle_p_similar" %in% names(tab)) {
      out[["MLE p (similar)"]] <- vapply(tab$mle_p_similar, dashboard_mle_p, character(1L))
    }
  }
  out
}

dashboard_ratings_boundary_export <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  mle_cats <- if (!is.null(use_mle)) {
    as.character(if (length(use_mle$active_categories)) use_mle$active_categories else use_mle$categories)
  } else character()

  if (is.null(fit)) {
    bs <- dashboard_clean_mle_df(use_mle$boundary_summary)
    n <- nrow(bs)
    labels <- vapply(seq_len(n), function(idx) {
      if (idx < length(mle_cats)) {
        sprintf("%s (%s | %s)", bs$boundary[idx], mle_cats[idx], mle_cats[idx + 1L])
      } else as.character(bs$boundary[idx])
    }, character(1L))
    return(data.frame(
      boundary = labels,
      mle_estimate = as.double(bs$estimate),
      mle_se = as.double(bs$se),
      mle_ci_low = as.double(bs$ci_low),
      mle_ci_high = as.double(bs$ci_high),
      mle_conf_level = rep(use_mle$conf_level, n),
      stringsAsFactors = FALSE
    ))
  }

  full_cats <- as.character(fit$categories)
  cut_key <- function(left, right) paste0(nchar(left), ":", left, "\r", right)
  mle_map <- list()
  extra_mle <- list()
  if (!is.null(use_mle) && nrow(use_mle$boundary_summary) > 0L) {
    bs <- dashboard_clean_mle_df(use_mle$boundary_summary)
    for (idx in seq_len(nrow(bs))) {
      if (idx < length(mle_cats)) {
        left <- mle_cats[idx]
        right <- mle_cats[idx + 1L]
        li <- match(left, full_cats)
        ri <- match(right, full_cats)
        if (!is.na(li) && !is.na(ri) && ri == li + 1L) {
          mle_map[[cut_key(left, right)]] <- bs[idx, , drop = FALSE]
        } else {
          extra_mle[[length(extra_mle) + 1L]] <- list(
            label = sprintf("MLE (%s | %s)", left, right),
            row = bs[idx, , drop = FALSE]
          )
        }
      }
    }
  }

  fbs <- fit$boundary_summary
  rows <- lapply(seq_len(nrow(fbs)), function(idx) {
    has_pair <- idx < length(full_cats)
    left <- if (has_pair) full_cats[idx] else ""
    right <- if (has_pair) full_cats[idx + 1L] else ""
    label <- if (has_pair) sprintf("%s (%s | %s)", fbs$boundary[idx], left, right) else as.character(fbs$boundary[idx])
    entry <- data.frame(
      boundary = label,
      mean = as.double(fbs$mean[idx]),
      sd = as.double(fbs$sd[idx]),
      median = as.double(fbs$median[idx]),
      hdi_low = as.double(fbs$hdi_low[idx]),
      hdi_high = as.double(fbs$hdi_high[idx]),
      hdi_level = level,
      stringsAsFactors = FALSE
    )
    if (!is.null(use_mle)) {
      matched <- if (has_pair) mle_map[[cut_key(left, right)]] else NULL
      entry$mle_estimate <- if (!is.null(matched)) as.double(matched$estimate) else NA_real_
      entry$mle_se <- if (!is.null(matched)) as.double(matched$se) else NA_real_
      entry$mle_ci_low <- if (!is.null(matched)) as.double(matched$ci_low) else NA_real_
      entry$mle_ci_high <- if (!is.null(matched)) as.double(matched$ci_high) else NA_real_
      entry$mle_conf_level <- use_mle$conf_level
    }
    entry
  })
  if (!is.null(use_mle) && length(extra_mle) > 0L) {
    for (item in extra_mle) {
      r <- item$row
      rows[[length(rows) + 1L]] <- data.frame(
        boundary = item$label,
        mean = NA_real_, sd = NA_real_, median = NA_real_,
        hdi_low = NA_real_, hdi_high = NA_real_, hdi_level = level,
        mle_estimate = as.double(r$estimate), mle_se = as.double(r$se),
        mle_ci_low = as.double(r$ci_low), mle_ci_high = as.double(r$ci_high),
        mle_conf_level = use_mle$conf_level,
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

dashboard_ratings_boundary_table <- function(fit, mle, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  tab <- dashboard_ratings_boundary_export(fit, use_mle, level)
  if (!nrow(tab)) return(data.frame())
  lvl <- dashboard_fmt_level(level)
  fmt <- function(x) vapply(x, dashboard_ratings_fmt, character(1L))
  out <- data.frame(Boundary = tab$boundary, check.names = FALSE, stringsAsFactors = FALSE)
  if (!is.null(fit)) {
    out[[if (!is.null(use_mle)) "Bayes mean" else "Mean"]] <- fmt(tab$mean)
    out[[if (!is.null(use_mle)) paste("Bayes", lvl, "HDI") else paste(lvl, "HDI")]] <- mapply(
      dashboard_ratings_interval, tab$hdi_low, tab$hdi_high
    )
  }
  if (!is.null(use_mle)) {
    out[["MLE"]] <- fmt(tab$mle_estimate)
    if (is.null(fit)) out$SE <- fmt(tab$mle_se)
    out[[paste("MLE", lvl, "CI")]] <- mapply(dashboard_ratings_interval, tab$mle_ci_low, tab$mle_ci_high)
  }
  out
}

dashboard_ratings_ideal_table <- function(fit, mle, level) {
  if (!is.null(fit) && !is.null(fit$ideal_proportions)) {
    tab <- fit$ideal_proportions
    out <- data.frame(
      Category = as.character(tab$category),
      Mean = vapply(tab$mean, dashboard_ratings_pct, character(1L)),
      interval = mapply(function(a, b) paste(dashboard_ratings_pct(a), "to", dashboard_ratings_pct(b)),
                        tab$hdi_low, tab$hdi_high),
      check.names = FALSE, stringsAsFactors = FALSE
    )
    names(out)[3L] <- paste(dashboard_fmt_level(level), "HDI")
    return(out)
  }
  if (!is.null(mle) && isTRUE(mle$converged) && !is.null(mle$ideal_proportions)) {
    tab <- mle$ideal_proportions
    return(data.frame(
      Category = as.character(tab$category),
      Probability = vapply(tab$probability, dashboard_ratings_pct, character(1L)),
      check.names = FALSE, stringsAsFactors = FALSE
    ))
  }
  NULL
}

dashboard_ratings_predicted_table <- function(fit, mle) {
  main <- fit %||% mle
  tab <- main$predicted_probs
  data.frame(
    Product = as.character(tab$product),
    Category = as.character(tab$category),
    Observed = vapply(tab$observed_prob, dashboard_ratings_pct, character(1L)),
    Predicted = vapply(tab$predicted_prob, dashboard_ratings_pct, character(1L)),
    check.names = FALSE, stringsAsFactors = FALSE
  )
}

dashboard_ratings_subject_table <- function(fit, level) {
  if (is.null(fit$subject_summary)) return(NULL)
  tab <- fit$subject_summary
  fmt <- function(x) vapply(x, dashboard_ratings_fmt, character(1L))
  out <- data.frame(
    Subject = as.character(tab$subject_id),
    Mean = fmt(tab$mean), SD = fmt(tab$sd), Median = fmt(tab$median),
    interval = mapply(dashboard_ratings_interval, tab$hdi_low, tab$hdi_high),
    check.names = FALSE, stringsAsFactors = FALSE
  )
  names(out)[5L] <- paste(dashboard_fmt_level(level), "HDI")
  out
}

dashboard_ratings_forest_height <- function(m) max(265L, 32L * m + 110L)
dashboard_ratings_bar_height <- function(m) max(240L, 32L * m + 95L)
dashboard_ratings_heatmap_height <- function(m) max(275L, 28L * m + 110L)

dashboard_plot_ratings_forest <- function(fit, mle, delta, level) {
  use_mle <- if (!is.null(mle) && isTRUE(mle$converged)) mle else NULL
  main <- fit %||% use_mle
  is_paired <- !is.null(fit) && !is.null(use_mle)
  products <- as.character(main$products)
  scale_type <- main$scale_type
  short <- dashboard_ranking_axis_labels(products)
  lvl <- dashboard_fmt_level(level)

  if (!is.null(fit)) {
    ordered <- fit$product_summary
    ordered$product <- as.character(ordered$product)
    if (identical(scale_type, "standard")) {
      ordered <- ordered[order(ordered$mean, -seq_len(nrow(ordered))), , drop = FALSE]
    } else {
      ordered <- ordered[match(rev(products), ordered$product), , drop = FALSE]
    }
    row_products <- ordered$product
  } else {
    ordered <- dashboard_clean_mle_df(use_mle$product_summary)
    ordered$product <- as.character(ordered$product)
    if (identical(scale_type, "standard")) {
      ordered <- ordered[order(ordered$estimate, -seq_len(nrow(ordered))), , drop = FALSE]
    } else {
      ordered <- ordered[match(rev(products), ordered$product), , drop = FALSE]
    }
    row_products <- ordered$product
  }
  y <- seq_along(row_products)
  labels <- short[match(row_products, products)]

  out <- data.frame()
  info <- character()
  types <- integer()
  symbols <- integer()
  legends <- character()

  if (!is.null(fit)) {
    b <- fit$product_summary
    b$product <- as.character(b$product)
    b <- b[match(row_products, b$product), , drop = FALSE]
    out <- rbind(out, data.frame(
      value = dashboard_clamp_zero(b$mean),
      lower = dashboard_clamp_zero(b$hdi_low),
      upper = dashboard_clamp_zero(b$hdi_high),
      position = y + if (is_paired) 0.14 else 0,
      model = "Bayesian",
      stringsAsFactors = FALSE
    ))
    info <- c(info, Bayesian = dashboard_accent)
    types <- c(types, Bayesian = 1L)
    symbols <- c(symbols, Bayesian = 19L)
    legends <- c(legends, Bayesian = paste0("Bayesian (", lvl, " HDI)"))
  }
  if (!is.null(use_mle)) {
    m <- dashboard_clean_mle_df(use_mle$product_summary)
    m$product <- as.character(m$product)
    m <- m[match(row_products, m$product), , drop = FALSE]
    out <- rbind(out, data.frame(
      value = dashboard_clamp_zero(m$estimate),
      lower = dashboard_clamp_zero(m$ci_low),
      upper = dashboard_clamp_zero(m$ci_high),
      position = y - if (is_paired) 0.14 else 0,
      model = "MLE",
      stringsAsFactors = FALSE
    ))
    info <- c(info, MLE = dashboard_slate)
    types <- c(types, MLE = 2L)
    symbols <- c(symbols, MLE = 5L)
    legends <- c(legends, MLE = paste0("Frequentist MLE (", lvl, " CI)"))
  }
  out$model <- factor(out$model, levels = names(info))
  xlab <- if (identical(scale_type, "jar")) {
    "Deviation from ideal (d′)"
  } else if (identical(scale_type, "relative")) {
    "Deviation from reference (d′)"
  } else {
    "Product location (d′)"
  }
  has_band <- is.numeric(delta) && length(delta) == 1L && is.finite(delta) && delta > 0

  if (dashboard_use_ggplot2()) {
    fig <- ggplot2::ggplot(out, ggplot2::aes(x = .data$value, y = .data$position, colour = .data$model))
    if (has_band) {
      fig <- fig + ggplot2::annotate(
        "rect", xmin = -delta, xmax = delta, ymin = -Inf, ymax = Inf,
        fill = dashboard_marker, alpha = 0.06
      )
    }
    return(fig +
      ggplot2::geom_vline(xintercept = 0, colour = dashboard_slate, linetype = "dashed") +
      ggplot2::geom_segment(ggplot2::aes(x = .data$lower, xend = .data$upper,
                                         yend = .data$position, linetype = .data$model), na.rm = TRUE) +
      ggplot2::geom_point(ggplot2::aes(shape = .data$model), size = 2.5, na.rm = TRUE) +
      ggplot2::scale_colour_manual(values = info, labels = legends, name = NULL) +
      ggplot2::scale_linetype_manual(values = types, labels = legends, name = NULL) +
      ggplot2::scale_shape_manual(values = symbols, labels = legends, name = NULL) +
      ggplot2::scale_y_continuous(breaks = y, labels = labels) +
      ggplot2::labs(x = xlab, y = NULL) + dashboard_plot_theme() +
      ggplot2::theme(legend.position = "top") +
      ggplot2::guides(colour = ggplot2::guide_legend(ncol = 1L)))
  }

  old <- graphics::par(mar = c(4, min(14, 2 + max(nchar(labels)) * 0.44), 3.2, 1))
  on.exit(graphics::par(old), add = TRUE)
  xlim <- range(c(0, if (has_band) c(-delta, delta), out$lower, out$upper, out$value), na.rm = TRUE)
  graphics::plot(out$value, out$position, type = "n", yaxt = "n", ylab = "", xlab = xlab, xlim = xlim)
  if (has_band) {
    usr <- graphics::par("usr")
    graphics::rect(-delta, usr[3L], delta, usr[4L],
                   col = grDevices::adjustcolor(dashboard_marker, alpha.f = 0.06), border = NA)
  }
  graphics::axis(2L, at = y, labels = labels, las = 1L, gap.axis = -1)
  graphics::abline(v = 0, col = dashboard_slate, lty = 2L)
  idx <- as.character(out$model)
  graphics::segments(out$lower, out$position, out$upper, out$position,
                     col = info[idx], lty = types[idx])
  graphics::points(out$value, out$position, col = info[idx], pch = symbols[idx])
  graphics::legend(x = mean(graphics::par("usr")[1:2]),
                   y = graphics::grconvertY(0.99, from = "nfc", to = "user"),
                   xjust = 0.5, yjust = 1, xpd = NA, bty = "n", legend = legends,
                   col = info, pch = symbols, lty = types, cex = 0.85)
  invisible(out)
}

dashboard_plot_ratings_prob_best <- function(fit) {
  products <- as.character(fit$products)
  tab <- fit$product_summary
  tab$product <- as.character(tab$product)
  tab <- tab[match(products, tab$product), , drop = FALSE]
  short <- dashboard_ranking_axis_labels(products)
  n <- length(products)
  df <- data.frame(
    position = rev(seq_len(n)),
    label = short,
    prob = as.double(tab$prob_best),
    text = vapply(tab$prob_best, dashboard_ratings_pct, character(1L)),
    stringsAsFactors = FALSE
  )
  xlab <- if (identical(fit$scale_type, "jar")) "Chance closest to ideal" else "Chance highest"
  if (dashboard_use_ggplot2()) {
    return(ggplot2::ggplot(df, ggplot2::aes(x = .data$prob, y = .data$position)) +
      ggplot2::geom_col(orientation = "y", fill = dashboard_accent, width = 0.65) +
      ggplot2::geom_text(ggplot2::aes(label = .data$text), hjust = -0.15, size = 3.6,
                         colour = dashboard_ink) +
      ggplot2::scale_x_continuous(limits = c(0, 1.15), breaks = seq(0, 1, 0.25),
                                  labels = function(x) paste0(round(100 * x), "%")) +
      ggplot2::scale_y_continuous(breaks = df$position, labels = df$label) +
      ggplot2::labs(x = xlab, y = NULL) + dashboard_plot_theme())
  }
  old <- graphics::par(mar = c(4, min(14, 2 + max(nchar(short)) * 0.44), 1, 2))
  on.exit(graphics::par(old), add = TRUE)
  y <- rev(seq_len(n))
  graphics::plot(c(0, 1.15), c(0.5, n + 0.5), type = "n", yaxt = "n", xaxt = "n", ylab = "", xlab = xlab)
  graphics::axis(1L, at = seq(0, 1, by = 0.25), labels = paste0(seq(0, 100, by = 25), "%"))
  graphics::axis(2L, at = y, labels = short, las = 1L, gap.axis = -1)
  graphics::rect(0, y - 0.32, df$prob, y + 0.32, col = dashboard_accent, border = NA)
  graphics::text(df$prob + 0.02, y, df$text, adj = 0, cex = 0.85)
  invisible(df)
}

dashboard_plot_ratings_ideal <- function(fit, mle) {
  if (!is.null(fit) && !is.null(fit$ideal_proportions)) {
    tab <- fit$ideal_proportions
    vals <- as.double(tab$mean)
    lo <- as.double(tab$hdi_low)
    hi <- as.double(tab$hdi_high)
    has_ci <- TRUE
  } else if (!is.null(mle) && isTRUE(mle$converged) && !is.null(mle$ideal_proportions)) {
    tab <- mle$ideal_proportions
    vals <- as.double(tab$probability)
    lo <- hi <- rep(NA_real_, length(vals))
    has_ci <- FALSE
  } else {
    return(invisible(NULL))
  }
  cats <- dashboard_ranking_axis_labels(as.character(tab$category))
  n <- length(cats)
  df <- data.frame(
    idx = seq_len(n), label = cats, val = vals, low = lo, high = hi,
    text = vapply(vals, dashboard_ratings_pct, character(1L)),
    stringsAsFactors = FALSE
  )
  top <- max(c(vals, if (has_ci) hi), na.rm = TRUE)
  ymax <- min(1.18, max(0.35, top * 1.24))
  if (dashboard_use_ggplot2()) {
    fig <- ggplot2::ggplot(df, ggplot2::aes(x = .data$idx, y = .data$val)) +
      ggplot2::geom_col(fill = dashboard_accent, width = 0.65)
    if (has_ci) {
      fig <- fig + ggplot2::geom_errorbar(
        ggplot2::aes(ymin = .data$low, ymax = .data$high), width = 0.18, colour = dashboard_ink
      )
    }
    label_y <- if (has_ci) pmax(df$val, df$high, na.rm = TRUE) else df$val
    df$label_y <- label_y
    return(fig +
      ggplot2::geom_text(data = df, ggplot2::aes(y = .data$label_y, label = .data$text), colour = dashboard_ink,
                         vjust = -0.35, size = 3.5) +
      ggplot2::scale_x_continuous(breaks = df$idx, labels = df$label) +
      ggplot2::scale_y_continuous(limits = c(0, ymax), labels = function(x) paste0(round(100 * x), "%")) +
      ggplot2::labs(x = NULL, y = "Expected probability") + dashboard_plot_theme())
  }
  old <- graphics::par(mar = c(5, 4.5, 1.5, 1))
  on.exit(graphics::par(old), add = TRUE)
  graphics::plot(c(0.5, n + 0.5), c(0, ymax), type = "n", xaxt = "n", yaxt = "n",
                 xlab = "", ylab = "Expected probability")
  ticks <- seq(0, min(1, ceiling(ymax * 4) / 4), by = 0.25)
  graphics::axis(2L, at = ticks, labels = paste0(round(100 * ticks), "%"), las = 1L)
  graphics::axis(1L, at = df$idx, labels = df$label, cex.axis = 0.85)
  graphics::rect(df$idx - 0.32, 0, df$idx + 0.32, df$val, col = dashboard_accent, border = NA)
  if (has_ci) {
    graphics::segments(df$idx, df$low, df$idx, df$high, col = dashboard_ink, lwd = 1.5)
  }
  label_y <- if (has_ci) pmax(df$val, df$high, na.rm = TRUE) else df$val
  graphics::text(df$idx, label_y + 0.03 * ymax, df$text, cex = 0.82)
  invisible(df)
}

dashboard_plot_ratings_superiority <- function(fit) {
  mat <- dashboard_ratings_superiority_matrix(fit)
  if (is.null(mat)) return(invisible(NULL))
  products <- rownames(mat)
  short <- dashboard_ranking_axis_labels(products)
  m <- nrow(mat)
  tab <- expand.grid(row = seq_len(m), col = seq_len(m))
  tab$y <- m + 1L - tab$row
  values <- as.vector(mat)
  colors <- dashboard_ranking_heatmap_colors(values)
  tab <- cbind(tab, colors, label = sprintf("%.0f%%", 100 * values))
  if (dashboard_use_ggplot2()) {
    fig <- ggplot2::ggplot(tab, ggplot2::aes(x = .data$col, y = .data$y)) +
      ggplot2::geom_tile(ggplot2::aes(fill = .data$fill), colour = dashboard_page, linewidth = 1.2) +
      ggplot2::scale_fill_identity() + ggplot2::scale_colour_identity() +
      ggplot2::scale_x_continuous(breaks = seq_len(m), labels = short, expand = c(0, 0)) +
      ggplot2::scale_y_continuous(breaks = seq_len(m), labels = rev(short), expand = c(0, 0)) +
      ggplot2::labs(x = "Column product", y = "Row product") + dashboard_plot_theme() +
      ggplot2::theme(axis.text.x = ggplot2::element_text(angle = if (m > 5L) 30 else 0,
                                                         hjust = if (m > 5L) 1 else 0.5, size = 9))
    fig <- fig + ggplot2::geom_text(
      ggplot2::aes(label = .data$label, colour = .data$foreground),
      size = if (m > 8L) 2.5 else 3.4
    )
    return(fig)
  }
  old <- graphics::par(mar = c(5, min(14, 2 + max(nchar(short)) * 0.44), 1, 1))
  on.exit(graphics::par(old), add = TRUE)
  palette <- unique(tab$fill)
  image_values <- t(matrix(match(tab$fill, palette), m, m)[m:1L, , drop = FALSE])
  graphics::image(seq_len(m), seq_len(m), image_values, col = palette,
                  breaks = seq(0.5, length(palette) + 0.5), axes = FALSE,
                  xlab = "Column product", ylab = "")
  graphics::axis(1L, at = seq_len(m), labels = short, cex.axis = 0.8, las = if (m > 5L) 2L else 1L)
  graphics::axis(2L, at = seq_len(m), labels = rev(short), las = 1L, cex.axis = 0.85)
  graphics::text(tab$col, tab$y, tab$label, col = tab$foreground, cex = if (m > 8L) 0.65 else 0.9)
  invisible(tab)
}

dashboard_ratings_code <- function(data, options, sampling = list(),
                                   comparison = FALSE, mle_only = FALSE) {
  preamble <- character()
  default_cats <- as.character(seq_len(data$n_categories))
  if (identical(data$format, "long")) {
    col_args <- vapply(names(data$frame), function(nm) {
      paste0(nm, " = ", dashboard_code_value(data$frame[[nm]]))
    }, character(1L))
    preamble <- paste0("data <- data.frame(\n  ", paste(col_args, collapse = ",\n  "),
                       ",\n  stringsAsFactors = FALSE\n)")
  }
  format_call <- function(var_name, runner, raw_args) {
    args <- raw_args
    if (identical(data$format, "wide") && !is.null(args$counts)) {
      if (is.matrix(args$counts)) {
        flat <- as.integer(t(args$counts))
        args$counts <- str2lang(sprintf(
          "matrix(%s, nrow = %dL, byrow = TRUE)",
          dashboard_code_value(flat), nrow(args$counts)
        ))
      }
      if (!is.null(args$categories) && identical(as.character(args$categories), default_cats)) {
        args$categories <- NULL
      }
    } else if (identical(data$format, "long")) {
      args$data <- quote(data)
    }
    if (identical(args$scale_type, "standard")) args$scale_type <- NULL
    if (is.null(args$reference)) args$reference <- NULL
    paste0(var_name, " <- ", dashboard_code_call(paste0("sensBayes::", runner), args),
           "\nprint(", var_name, "$product_summary)")
  }
  terms <- character()
  if (!mle_only) {
    runner <- if (isTRUE(options$hierarchical)) "hierarchical_ratings_bayes" else "ratings_bayes"
    terms <- c(terms, format_call("fit", runner, c(dashboard_ratings_arguments(data, options), sampling)))
  }
  if ((comparison || mle_only) && !isTRUE(options$hierarchical)) {
    terms <- c(terms, format_call("mle", "ratings_mle", dashboard_ratings_mle_arguments(data, options)))
  }
  paste(c(preamble, terms), collapse = "\n\n")
}
